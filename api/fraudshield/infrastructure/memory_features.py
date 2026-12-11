"""In-memory feature store: used for offline training replay, unit tests and as the reference for the Redis store."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from fraudshield.domain.features import DAY_MS, CardSnapshot, PastTxn
from fraudshield.domain.transaction import Transaction


@dataclass
class _CardState:
    events: dict[str, PastTxn] = field(default_factory=dict)  # txn_id -> event
    last_ts_ms: int | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    count: int = 0
    mean: float = 0.0
    merchants: set[str] = field(default_factory=set)


class InMemoryFeatureStore:
    def __init__(self) -> None:
        self._cards: dict[str, _CardState] = defaultdict(_CardState)
        self._seen: set[str] = set()

    def reset(self) -> None:
        self._cards.clear()
        self._seen.clear()

    def snapshot_and_record(self, txn: Transaction) -> CardSnapshot:
        card = self._cards[txn.card_id]
        now = txn.ts_ms
        recent = sorted(
            (p for p in card.events.values() if now - DAY_MS <= p.ts_ms <= now),
            key=lambda p: (p.ts_ms, p.amount),
        )
        snap = CardSnapshot(
            recent=tuple(recent),
            last_ts_ms=card.last_ts_ms,
            last_lat=card.last_lat,
            last_lon=card.last_lon,
            lifetime_count=card.count,
            lifetime_mean_amount=card.mean,
            merchant_seen_before=txn.merchant_id in card.merchants,
            is_duplicate=txn.txn_id in self._seen,
        )
        if snap.is_duplicate:
            return snap
        self._seen.add(txn.txn_id)
        card.events[txn.txn_id] = PastTxn(now, txn.amount, txn.merchant_id)
        if card.last_ts_ms is None or now >= card.last_ts_ms:
            card.last_ts_ms, card.last_lat, card.last_lon = now, txn.lat, txn.lon
        card.count += 1
        card.mean += (txn.amount - card.mean) / card.count
        card.merchants.add(txn.merchant_id)
        cutoff = (card.last_ts_ms or now) - DAY_MS
        card.events = {k: v for k, v in card.events.items() if v.ts_ms >= cutoff}
        return snap
