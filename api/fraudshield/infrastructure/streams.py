"""Redis Streams transport: producer, consumer-group worker, retry via XAUTOCLAIM, dead-letter stream.

Delivery is at-least-once. Exactly-once *effects* come from idempotency further down: the feature store ignores a
txn_id it already recorded and the repository inserts ``ON CONFLICT DO NOTHING``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import redis

from fraudshield.application.scoring import ScoringService
from fraudshield.domain.transaction import Channel, InvalidTransaction, Transaction

log = logging.getLogger(__name__)
STREAM_MAXLEN = 200_000


def to_payload(txn: Transaction) -> dict[str, Any]:
    return {
        "txn_id": txn.txn_id,
        "card_id": txn.card_id,
        "merchant_id": txn.merchant_id,
        "mcc": txn.mcc,
        "amount": txn.amount,
        "channel": txn.channel.value,
        "country": txn.country,
        "lat": txn.lat,
        "lon": txn.lon,
        "ts": txn.ts.isoformat(),
    }


def from_payload(data: dict[str, Any]) -> Transaction:
    try:
        return Transaction(
            txn_id=str(data["txn_id"]),
            card_id=str(data["card_id"]),
            merchant_id=str(data["merchant_id"]),
            mcc=int(data["mcc"]),
            amount=float(data["amount"]),
            channel=Channel(data["channel"]),
            country=str(data["country"]),
            lat=float(data["lat"]),
            lon=float(data["lon"]),
            ts=datetime.fromisoformat(str(data["ts"])),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise InvalidTransaction(f"malformed transaction payload: {exc}") from exc


class StreamPublisher:
    def __init__(self, client: redis.Redis, stream: str) -> None:
        self._r = client
        self._stream = stream

    def publish(self, txn: Transaction) -> str:
        return str(
            self._r.xadd(self._stream, {"payload": json.dumps(to_payload(txn))}, maxlen=STREAM_MAXLEN, approximate=True)
        )

    def publish_many(self, txns: list[Transaction]) -> int:
        pipe = self._r.pipeline(transaction=False)
        for t in txns:
            pipe.xadd(self._stream, {"payload": json.dumps(to_payload(t))}, maxlen=STREAM_MAXLEN, approximate=True)
        pipe.execute()
        return len(txns)


@dataclass(frozen=True, slots=True)
class WorkerStats:
    processed: int = 0
    duplicates: int = 0
    dead_lettered: int = 0
    failed: int = 0


class StreamWorker:
    def __init__(
        self,
        client: redis.Redis,
        service: ScoringService,
        *,
        stream: str,
        decisions_stream: str,
        dead_letter_stream: str,
        group: str,
        consumer: str,
        max_deliveries: int = 3,
        claim_idle_ms: int = 15_000,
    ) -> None:
        self._r = client
        self._service = service
        self._stream = stream
        self._decisions = decisions_stream
        self._dead = dead_letter_stream
        self._group = group
        self._consumer = consumer
        self._max_deliveries = max_deliveries
        self._claim_idle_ms = claim_idle_ms
        try:
            self._r.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def run_once(self, *, count: int = 100, block_ms: int = 1000) -> WorkerStats:
        stats = WorkerStats()
        stats = self._merge(stats, self._handle_batch(self._reclaim(count)))
        resp: Any = self._r.xreadgroup(self._group, self._consumer, {self._stream: ">"}, count=count, block=block_ms)
        if resp:
            stats = self._merge(stats, self._handle_batch(resp[0][1]))
        return stats

    def drain(self, *, idle_rounds: int = 2, block_ms: int = 100) -> WorkerStats:
        """Process until the stream and pending list are empty (tests, batch jobs)."""
        total = WorkerStats()
        idle = 0
        while idle < idle_rounds:
            s = self.run_once(block_ms=block_ms)
            total = self._merge(total, s)
            idle = idle + 1 if (s.processed + s.duplicates + s.dead_lettered + s.failed) == 0 else 0
        return total

    # ---- internals -------------------------------------------------------------------------------------------------
    def _reclaim(self, count: int) -> list[tuple[str, dict[str, str]]]:
        """Take over messages a crashed or failing consumer left unacknowledged."""
        result: Any = self._r.xautoclaim(
            self._stream, self._group, self._consumer, min_idle_time=self._claim_idle_ms, start_id="0-0", count=count
        )
        return list(result[1])

    def _delivery_count(self, message_id: str) -> int:
        rows = self._r.xpending_range(self._stream, self._group, min=message_id, max=message_id, count=1)
        return int(rows[0]["times_delivered"]) if rows else 1

    def _handle_batch(self, messages: list[tuple[str, dict[str, str]]]) -> WorkerStats:
        stats = WorkerStats()
        for message_id, fields in messages:
            stats = self._merge(stats, self._handle(message_id, fields))
        return stats

    def _handle(self, message_id: str, fields: dict[str, str]) -> WorkerStats:
        try:
            txn = from_payload(json.loads(fields["payload"]))
            scored = self._service.score(txn)
        except (InvalidTransaction, KeyError, json.JSONDecodeError) as exc:
            # A poison message can never succeed: park it immediately, do not burn retries on it.
            self._dead_letter(message_id, fields, f"invalid: {exc}")
            return WorkerStats(dead_lettered=1)
        except Exception as exc:  # transient infrastructure failure: leave it pending, XAUTOCLAIM redelivers it
            deliveries = self._delivery_count(message_id)
            if deliveries >= self._max_deliveries:
                self._dead_letter(message_id, fields, f"gave up after {deliveries} deliveries: {exc!r}")
                return WorkerStats(dead_lettered=1)
            log.warning("message %s failed (delivery %d): %r", message_id, deliveries, exc)
            return WorkerStats(failed=1)
        self._r.xadd(
            self._decisions,
            {"txn_id": scored.txn.txn_id, "decision": scored.decision.value, "score": f"{scored.score:.6f}"},
            maxlen=STREAM_MAXLEN,
            approximate=True,
        )
        self._r.xack(self._stream, self._group, message_id)
        return WorkerStats(processed=0 if scored.duplicate else 1, duplicates=1 if scored.duplicate else 0)

    def _dead_letter(self, message_id: str, fields: dict[str, str], reason: str) -> None:
        entry: dict[Any, Any] = {"original_id": message_id, "reason": reason}
        entry.update(fields)
        self._r.xadd(self._dead, entry)
        self._r.xack(self._stream, self._group, message_id)

    @staticmethod
    def _merge(a: WorkerStats, b: WorkerStats) -> WorkerStats:
        return WorkerStats(
            a.processed + b.processed,
            a.duplicates + b.duplicates,
            a.dead_lettered + b.dead_lettered,
            a.failed + b.failed,
        )
