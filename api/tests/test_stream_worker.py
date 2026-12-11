from __future__ import annotations

import json
from typing import Any

import pytest

from fraudshield.application.ports import Scored
from fraudshield.composition import Container
from fraudshield.domain.generator import generate
from fraudshield.domain.transaction import Transaction
from fraudshield.infrastructure.streams import to_payload
from tests.helpers import make_txn

pytestmark = pytest.mark.integration


def total(stats: Any) -> int:
    return int(stats.processed + stats.duplicates + stats.dead_lettered)


def test_stream_to_database_end_to_end(container: Container) -> None:
    data = generate(seed=31, cards=40, days=3, id_prefix="e2e-")[:400]
    container.publisher.publish_many([d.txn for d in data])
    stats = container.worker("w1").drain()
    assert stats.processed == len(data) and stats.dead_lettered == 0
    assert sum(container.repo.stats()["decisions"].values()) == len(data)
    assert container.redis.xlen(container.settings.decisions_stream) == len(data)
    assert container.redis.xpending(container.settings.stream_name, container.settings.consumer_group)["pending"] == 0


def test_publishing_the_same_transaction_twice_yields_one_decision(container: Container) -> None:
    t = make_txn(txn_id="dup-1")
    container.publisher.publish(t)
    container.publisher.publish(t)
    stats = container.worker("w1").drain()
    assert (stats.processed, stats.duplicates) == (1, 1)
    assert sum(container.repo.stats()["decisions"].values()) == 1


def test_poison_messages_go_to_the_dead_letter_stream_immediately(container: Container) -> None:
    r, s = container.redis, container.settings
    r.xadd(s.stream_name, {"payload": "{not json"})
    r.xadd(s.stream_name, {"payload": json.dumps({"txn_id": "x"})})
    r.xadd(s.stream_name, {"payload": json.dumps({**to_payload(make_txn()), "amount": -3})})
    container.publisher.publish(make_txn(txn_id="good-1"))
    stats = container.worker("w1").drain()
    assert stats.dead_lettered == 3 and stats.processed == 1
    dead: Any = r.xrange(s.dead_letter_stream)
    assert len(dead) == 3 and all("reason" in fields and "payload" in fields for _, fields in dead)
    assert r.xpending(s.stream_name, s.consumer_group)["pending"] == 0


class FlakyScoring:
    """Fails the first N calls like a database outage would, then behaves."""

    def __init__(self, real: Any, failures: int) -> None:
        self._real, self.failures = real, failures

    def score(self, txn: Transaction) -> Scored:
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("database unavailable")
        return self._real.score(txn)  # type: ignore[no-any-return]


def test_transient_failures_are_retried_until_they_succeed(container: Container) -> None:
    container.publisher.publish(make_txn(txn_id="retry-1"))
    worker = container.worker("w1")
    worker._service = FlakyScoring(container.scoring, failures=2)  # type: ignore[assignment]
    first = worker.run_once(block_ms=50)
    assert (first.failed, first.processed) == (1, 0)
    assert worker.drain().processed == 1  # redelivered via XAUTOCLAIM, then succeeds
    assert container.repo.get_decision("retry-1") is not None


def test_a_message_that_keeps_failing_is_dead_lettered_after_max_deliveries(container: Container) -> None:
    container.publisher.publish(make_txn(txn_id="doomed-1"))
    worker = container.worker("w1")
    worker._service = FlakyScoring(container.scoring, failures=10**6)  # type: ignore[assignment]
    stats = worker.drain()
    assert stats.dead_lettered == 1
    entries: Any = container.redis.xrange(container.settings.dead_letter_stream)
    entry = entries[0][1]
    assert "gave up after 3 deliveries" in entry["reason"]
    assert container.repo.get_decision("doomed-1") is None


def test_a_crashed_consumers_messages_are_taken_over_by_another(container: Container) -> None:
    r, s = container.redis, container.settings
    container.publisher.publish_many([make_txn(i, txn_id=f"orphan-{i}") for i in range(5)])
    crashed = container.worker("crashed")
    r.xreadgroup(s.consumer_group, "crashed", {s.stream_name: ">"}, count=5)  # delivered, never acknowledged
    assert r.xpending(s.stream_name, s.consumer_group)["pending"] == 5
    assert crashed is not None
    survivor = container.worker("survivor")
    assert survivor.drain().processed == 5
    assert r.xpending(s.stream_name, s.consumer_group)["pending"] == 0


def test_two_consumers_in_one_group_split_the_work_without_overlap(container: Container) -> None:
    data = generate(seed=32, cards=60, days=3, id_prefix="split-")[:300]
    container.publisher.publish_many([d.txn for d in data])
    a, b = container.worker("a"), container.worker("b")
    handled = 0
    while handled < len(data):
        s1, s2 = a.run_once(count=25, block_ms=50), b.run_once(count=25, block_ms=50)
        handled += total(s1) + total(s2)
    assert handled == len(data)
    assert sum(container.repo.stats()["decisions"].values()) == len(data)
