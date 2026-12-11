from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import redis

from fraudshield.domain.features import compute_features
from fraudshield.domain.generator import generate
from fraudshield.infrastructure.memory_features import InMemoryFeatureStore
from fraudshield.infrastructure.redis_features import RedisFeatureStore
from tests.helpers import T0, make_txn

pytestmark = pytest.mark.integration


def test_redis_store_matches_the_in_memory_reference_on_a_realistic_stream(redis_client: redis.Redis) -> None:
    """Training uses the in-memory store, serving uses Redis: they must produce identical features (no skew)."""
    data = generate(seed=11, cards=250, days=12)
    mem, rds = InMemoryFeatureStore(), RedisFeatureStore(redis_client)
    mismatches = 0
    for item in data:
        a = compute_features(item.txn, mem.snapshot_and_record(item.txn)).values
        b = compute_features(item.txn, rds.snapshot_and_record(item.txn)).values
        if a != pytest.approx(b, rel=1e-12, abs=1e-12):
            mismatches += 1
    assert len(data) > 4000
    assert mismatches == 0


def test_redelivery_is_not_counted_twice(redis_client: redis.Redis) -> None:
    store = RedisFeatureStore(redis_client)
    store.snapshot_and_record(make_txn(1, minutes=-5))
    again = make_txn(2)
    first = store.snapshot_and_record(again)
    second = store.snapshot_and_record(again)
    third = store.snapshot_and_record(make_txn(3, minutes=5))
    assert not first.is_duplicate and second.is_duplicate
    assert [p.amount for p in third.recent].count(100.0) == 2  # txn 1 and txn 2, each exactly once
    assert third.lifetime_count == 2


def test_concurrent_transactions_of_one_card_all_see_each_other(redis_client: redis.Redis) -> None:
    """The Lua script makes read+write atomic: with a naive GET-then-SET, parallel requests would miss each other."""
    store = RedisFeatureStore(redis_client)
    n = 60
    txns = [
        make_txn(i, amount=10.0 + i, at=T0) for i in range(n)
    ]  # identical event time: everyone must see all earlier writers
    with ThreadPoolExecutor(max_workers=12) as pool:
        counts = sorted(len(s.recent) for s in pool.map(store.snapshot_and_record, txns))
    assert counts == list(
        range(n)
    )  # a permutation: exactly one transaction saw 0 predecessors, one saw 1, ... one saw 59


def test_idle_cards_expire(redis_client: redis.Redis) -> None:
    store = RedisFeatureStore(redis_client)
    store.snapshot_and_record(make_txn(1))
    ttl = redis_client.ttl("fs:card-1:ev")
    assert 30 * 24 * 3600 < ttl <= 35 * 24 * 3600


def test_reset_removes_only_feature_keys(redis_client: redis.Redis) -> None:
    redis_client.set("other:key", "1")
    store = RedisFeatureStore(redis_client)
    store.snapshot_and_record(make_txn(1))
    store.reset()
    assert redis_client.get("other:key") == "1"
    assert not list(redis_client.scan_iter(match="fs:*"))
