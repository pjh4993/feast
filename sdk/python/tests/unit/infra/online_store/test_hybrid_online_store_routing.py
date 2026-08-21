"""Routing behaviour of HybridOnlineStore's infra methods (`update` / `teardown`).

These are the paths `feast apply` and `feast teardown` take. Nothing here connects
to a backend: each one is a recorder, so what is asserted is the routing decision —
which backend is asked for which FeatureViews — which is the whole job of the class.
"""

from typing import List

import pytest

from feast import Entity, FeatureView, Field, FileSource, RepoConfig, ValueType
from feast.infra.online_stores.hybrid_online_store.hybrid_online_store import (
    HybridOnlineStore,
    HybridOnlineStoreConfig,
)
from feast.types import PrimitiveFeastType

ROUTING_TAG = "team"


class RecordingOnlineStore:
    """Stands in for a backend, remembering what it was asked to do."""

    def __init__(self):
        self.updates: List[dict] = []
        self.teardowns: List[dict] = []

    def update(
        self,
        config,
        tables_to_delete,
        tables_to_keep,
        entities_to_delete,
        entities_to_keep,
        partial,
    ):
        self.updates.append(
            {
                "config": config,
                "keep": [t.name for t in tables_to_keep],
                "delete": [t.name for t in tables_to_delete],
            }
        )

    def teardown(self, config, tables, entities):
        self.teardowns.append({"config": config, "tables": [t.name for t in tables]})


@pytest.fixture
def entity():
    return Entity(name="id", join_keys=["id"], value_type=ValueType.INT64)


@pytest.fixture
def view(entity):
    source = FileSource(path="/tmp/hybrid_routing.parquet", timestamp_field="ts")

    def make(name: str, backend: str = None, tags: dict = None) -> FeatureView:
        return FeatureView(
            name=name,
            entities=[entity],
            schema=[Field(name="feature1", dtype=PrimitiveFeastType.INT64)],
            online=True,
            tags={ROUTING_TAG: backend} if backend else (tags or {}),
            source=source,
        )

    return make


@pytest.fixture
def config():
    """A hybrid config with two backends and an explicit, non-default routing tag."""
    return RepoConfig(
        registry="test-registry.db",
        project="test_project",
        provider="local",
        online_store=HybridOnlineStoreConfig(
            routing_tag=ROUTING_TAG,
            online_stores=[
                HybridOnlineStoreConfig.OnlineStoresWithConfig(
                    type="redis",
                    conf={"redis_type": "redis", "connection_string": "localhost:6379"},
                ),
                HybridOnlineStoreConfig.OnlineStoresWithConfig(
                    type="sqlite", conf={"path": "/tmp/hybrid_routing.db"}
                ),
            ],
        ),
        offline_store=None,
    )


@pytest.fixture
def store(monkeypatch):
    """A HybridOnlineStore whose backends are recorders, keyed by tag value."""
    hybrid = HybridOnlineStore()
    backends = {}

    def fake_get_online_store(tribe, cfg):
        if tribe not in ("redis", "sqlite"):
            return None
        return backends.setdefault(tribe, RecordingOnlineStore())

    monkeypatch.setattr(hybrid, "_get_online_store", fake_get_online_store)
    hybrid.backends = backends
    return hybrid


def test_update_applies_every_view_not_just_the_first(store, config, view, entity):
    """The regression: `update` used to fail on the second FeatureView.

    It rebound its own `config` to the routed backend's, and a backend config has
    no `routing_tag`, so the next view looked for the default tag name and raised.
    """
    views = [view("a", "redis"), view("b", "redis"), view("c", "sqlite")]

    store.update(config, [], views, [], [entity], partial=False)

    assert store.backends["redis"].updates[0]["keep"] == ["a", "b"]
    assert store.backends["sqlite"].updates[0]["keep"] == ["c"]


def test_each_backend_is_called_once_with_only_its_own_views(
    store, config, view, entity
):
    """Every backend used to receive the whole `tables_to_keep` list.

    With a single backend that is invisible; with two it means each backend is
    asked to create every table in the registry, which defeats the routing the
    class exists to do.
    """
    views = [view("a", "redis"), view("b", "sqlite"), view("c", "redis")]

    store.update(config, [], views, [], [entity], partial=False)

    assert len(store.backends["redis"].updates) == 1
    assert len(store.backends["sqlite"].updates) == 1
    assert store.backends["redis"].updates[0]["keep"] == ["a", "c"]
    assert store.backends["sqlite"].updates[0]["keep"] == ["b"]


def test_tables_to_delete_are_routed_too(store, config, view, entity):
    """Deletions used to be forwarded to whichever backend a *kept* view selected."""
    store.update(
        config,
        [view("gone", "sqlite")],
        [view("stays", "redis")],
        [],
        [entity],
        partial=False,
    )

    assert store.backends["redis"].updates[0] == {
        "config": store.backends["redis"].updates[0]["config"],
        "keep": ["stays"],
        "delete": [],
    }
    assert store.backends["sqlite"].updates[0]["delete"] == ["gone"]
    assert store.backends["sqlite"].updates[0]["keep"] == []


def test_the_backend_receives_its_own_config(store, config, view, entity):
    """Each backend must be handed its own resolved config, not the hybrid one."""
    store.update(config, [], [view("a", "sqlite")], [], [entity], partial=False)

    delivered = store.backends["sqlite"].updates[0]["config"]
    assert delivered.online_config["type"] == "sqlite"
    assert delivered.online_config["path"] == "/tmp/hybrid_routing.db"


def test_untagged_view_raises_naming_the_configured_tag(store, config, view, entity):
    """The error used to say 'tribe' whatever `routing_tag` was set to.

    That is what made the failure read as a bad FeatureView or a bad repo config
    when neither was wrong.
    """
    views = [view("tagged", "redis"), view("untagged")]

    with pytest.raises(ValueError, match=f"must have a '{ROUTING_TAG}' tag"):
        store.update(config, [], views, [], [entity], partial=False)


def test_unroutable_tag_value_raises(store, config, view, entity):
    """A tag naming a backend that is not configured."""
    with pytest.raises(NotImplementedError, match="No online store found"):
        store.update(config, [], [view("a", "cassandra")], [], [entity], partial=False)


def test_update_leaves_the_callers_config_alone(store, config, view, entity):
    """The parent config must survive the walk — it is what routing is read from."""
    store.update(
        config,
        [],
        [view("a", "redis"), view("b", "sqlite")],
        [],
        [entity],
        partial=False,
    )

    assert config.online_store.routing_tag == ROUTING_TAG
    assert len(config.online_store.online_stores) == 2


def test_prepare_repo_conf_does_not_mutate_its_input(config):
    """`_prepare_repo_conf` used to assign straight onto the caller's RepoConfig."""
    hybrid = HybridOnlineStore()
    backend_conf_before = dict(config.online_store.online_stores[1].conf)

    hybrid._prepare_repo_conf(config, "sqlite")

    assert config.online_store.routing_tag == ROUTING_TAG
    assert config.online_store.online_stores[1].conf == backend_conf_before


def test_teardown_routes_each_backend_its_own_tables(store, config, view, entity):
    """Teardown walked every (table, store config) pair and rebound `config` as it went."""
    views = [view("a", "redis"), view("b", "sqlite"), view("c", "redis")]

    store.teardown(config, views, [entity])

    assert store.backends["redis"].teardowns[0]["tables"] == ["a", "c"]
    assert store.backends["sqlite"].teardowns[0]["tables"] == ["b"]
    assert len(store.backends["redis"].teardowns) == 1


def test_teardown_skips_untagged_tables(store, config, view, entity):
    """Nothing was routed for them, so there is nothing to tear down — and no error."""
    store.teardown(config, [view("a", "redis"), view("untagged")], [entity])

    assert store.backends["redis"].teardowns[0]["tables"] == ["a"]
