"""Feature extraction: the single definition used by training AND serving.

The feature store only hands over a ``CardSnapshot`` (what we knew about the card strictly BEFORE this
transaction). ``compute_features`` is a pure function of (transaction, snapshot). Because both the offline
training replay and the online Redis path call this exact function, training/serving skew can only come from
the snapshot, and the snapshot is covered by a parity test between the in-memory and the Redis store.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import timedelta

from fraudshield.domain.transaction import Channel, Transaction

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
EARTH_RADIUS_KM = 6371.0088
HOME_COUNTRY = "TR"
NIGHT_HOURS = range(0, 6)  # local night: 00:00-05:59 (Europe/Istanbul is UTC+3, handled by LOCAL_UTC_OFFSET)
LOCAL_UTC_OFFSET = timedelta(hours=3)
SMALL_AMOUNT_TRY = 10.0  # card-testing probes are tiny
MIN_SECONDS_FOR_SPEED = 60.0  # avoid absurd speeds from near-simultaneous events
NO_HISTORY_SECONDS = 30 * 24 * 3600.0  # "never seen" is encoded as a month of silence, keeps the column numeric

FEATURE_NAMES: tuple[str, ...] = (
    "amount",
    "log_amount",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_1h",
    "distinct_merchants_1h",
    "small_txn_count_1h",
    "seconds_since_last",
    "distance_from_last_km",
    "implied_speed_kmh",
    "amount_vs_avg_ratio",
    "is_night",
    "is_new_merchant",
    "is_foreign",
    "is_online",
    "is_atm",
    "mcc_risk",
)

# Static category risk prior (share of chargebacks, scaled). In production this is a learned/maintained table.
MCC_RISK: dict[int, float] = {
    5732: 0.8,  # electronics
    5944: 0.7,  # jewelry
    6051: 0.9,  # quasi-cash / crypto
    7995: 0.9,  # gambling
    4829: 0.8,  # wire transfer
    5816: 0.6,  # digital goods
    5411: 0.1,  # grocery
    5812: 0.1,  # restaurants
    5541: 0.1,  # fuel
    4111: 0.05,  # transit
}
DEFAULT_MCC_RISK = 0.3


@dataclass(frozen=True, slots=True)
class PastTxn:
    ts_ms: int
    amount: float
    merchant_id: str


@dataclass(frozen=True, slots=True)
class CardSnapshot:
    """Everything the store knew about a card strictly before the transaction being scored."""

    recent: tuple[PastTxn, ...] = ()  # events within the last 24 h, oldest first
    last_ts_ms: int | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    lifetime_count: int = 0
    lifetime_mean_amount: float = 0.0
    merchant_seen_before: bool = False
    is_duplicate: bool = False  # the store already processed this txn_id (at-least-once redelivery)


@dataclass(frozen=True, slots=True)
class FeatureVector:
    values: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> list[float]:
        return [self.values[name] for name in FEATURE_NAMES]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def compute_features(txn: Transaction, snap: CardSnapshot) -> FeatureVector:
    now = txn.ts_ms
    last_hour = [p for p in snap.recent if now - p.ts_ms <= HOUR_MS]
    last_day = [p for p in snap.recent if now - p.ts_ms <= DAY_MS]

    if snap.last_ts_ms is None or snap.last_lat is None or snap.last_lon is None:
        seconds_since = NO_HISTORY_SECONDS
        distance = 0.0
        speed = 0.0
    else:
        seconds_since = max(0.0, (now - snap.last_ts_ms) / 1000.0)
        distance = haversine_km(snap.last_lat, snap.last_lon, txn.lat, txn.lon)
        speed = distance / (max(seconds_since, MIN_SECONDS_FOR_SPEED) / 3600.0)

    ratio = txn.amount / snap.lifetime_mean_amount if snap.lifetime_count > 0 and snap.lifetime_mean_amount > 0 else 1.0
    local_hour = (txn.ts + LOCAL_UTC_OFFSET).hour

    values = {
        "amount": txn.amount,
        "log_amount": math.log1p(txn.amount),
        "txn_count_1h": float(len(last_hour)),
        "txn_count_24h": float(len(last_day)),
        "amount_sum_1h": float(sum(p.amount for p in last_hour)),
        "distinct_merchants_1h": float(len({p.merchant_id for p in last_hour})),
        "small_txn_count_1h": float(sum(1 for p in last_hour if p.amount <= SMALL_AMOUNT_TRY)),
        "seconds_since_last": seconds_since,
        "distance_from_last_km": distance,
        "implied_speed_kmh": speed,
        "amount_vs_avg_ratio": ratio,
        "is_night": 1.0 if local_hour in NIGHT_HOURS else 0.0,
        "is_new_merchant": 0.0 if snap.merchant_seen_before else 1.0,
        "is_foreign": 0.0 if txn.country == HOME_COUNTRY else 1.0,
        "is_online": 1.0 if txn.channel is Channel.ONLINE else 0.0,
        "is_atm": 1.0 if txn.channel is Channel.ATM else 0.0,
        "mcc_risk": MCC_RISK.get(txn.mcc, DEFAULT_MCC_RISK),
    }
    return FeatureVector(values)
