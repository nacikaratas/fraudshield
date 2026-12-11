from __future__ import annotations

from datetime import timedelta

import pytest

from fraudshield.domain.features import FEATURE_NAMES, CardSnapshot, compute_features, haversine_km
from fraudshield.domain.transaction import Channel
from fraudshield.infrastructure.memory_features import InMemoryFeatureStore
from tests.helpers import ANKARA, BERLIN, ISTANBUL, T0, make_txn


def features_of(store: InMemoryFeatureStore, txn):  # type: ignore[no-untyped-def]
    return compute_features(txn, store.snapshot_and_record(txn)).values


def test_haversine_known_distances() -> None:
    assert haversine_km(*ISTANBUL, *ANKARA) == pytest.approx(350, abs=10)
    assert haversine_km(*ISTANBUL, *BERLIN) == pytest.approx(1735, abs=30)
    assert haversine_km(*ISTANBUL, *ISTANBUL) == 0.0


def test_first_transaction_has_neutral_history_features() -> None:
    f = features_of(InMemoryFeatureStore(), make_txn(amount=250))
    assert f["txn_count_1h"] == 0 and f["txn_count_24h"] == 0
    assert f["distance_from_last_km"] == 0 and f["implied_speed_kmh"] == 0
    assert f["amount_vs_avg_ratio"] == 1.0
    assert f["is_new_merchant"] == 1.0
    assert f["seconds_since_last"] > 86_400  # "never seen" is encoded as a long silence


def test_feature_vector_has_every_declared_feature() -> None:
    f = features_of(InMemoryFeatureStore(), make_txn())
    assert set(f) == set(FEATURE_NAMES)


def test_velocity_windows_exclude_old_transactions() -> None:
    store = InMemoryFeatureStore()
    store.snapshot_and_record(make_txn(1, minutes=-300))  # 5 h ago: in 24h, not in 1h
    store.snapshot_and_record(make_txn(2, minutes=-30))
    store.snapshot_and_record(make_txn(3, minutes=-5))
    f = features_of(store, make_txn(4))
    assert f["txn_count_1h"] == 2
    assert f["txn_count_24h"] == 3


def test_amount_ratio_uses_the_cards_own_history() -> None:
    store = InMemoryFeatureStore()
    for i, amount in enumerate((100, 100, 100, 100)):
        store.snapshot_and_record(make_txn(i, amount=amount, minutes=-600 + i))
    assert features_of(store, make_txn(9, amount=1000))["amount_vs_avg_ratio"] == pytest.approx(10.0)


def test_impossible_travel_speed() -> None:
    store = InMemoryFeatureStore()
    store.snapshot_and_record(make_txn(1, where=ISTANBUL, minutes=-30))
    f = features_of(store, make_txn(2, where=BERLIN, country="DE"))
    assert f["distance_from_last_km"] == pytest.approx(1735, abs=30)
    assert f["implied_speed_kmh"] == pytest.approx(3470, abs=80)  # ~1735 km in half an hour
    assert f["is_foreign"] == 1.0


def test_speed_uses_a_floor_for_the_time_gap_never_dividing_by_zero() -> None:
    store = InMemoryFeatureStore()
    store.snapshot_and_record(make_txn(1, where=ISTANBUL))
    f = features_of(store, make_txn(2, where=ANKARA))  # same instant, 350 km apart
    assert f["implied_speed_kmh"] == pytest.approx(
        350 * 60, rel=0.03
    )  # 350 km over the 60 s floor: finite, and loudly impossible


def test_new_merchant_flag_flips_after_first_visit() -> None:
    store = InMemoryFeatureStore()
    assert features_of(store, make_txn(1, merchant="shop"))["is_new_merchant"] == 1.0
    assert features_of(store, make_txn(2, merchant="shop", minutes=5))["is_new_merchant"] == 0.0


@pytest.mark.parametrize(
    ("utc_hour", "night"), [(21, 1.0), (22, 1.0), (23, 1.0), (0, 1.0), (2, 1.0), (3, 0.0), (12, 0.0)]
)  # Istanbul is UTC+3: 21:00 UTC = 00:00 local
def test_night_is_local_time(utc_hour: int, night: float) -> None:
    txn = make_txn(at=T0.replace(hour=utc_hour))
    assert features_of(InMemoryFeatureStore(), txn)["is_night"] == night


def test_small_online_charges_are_counted() -> None:
    store = InMemoryFeatureStore()
    for i in range(4):
        store.snapshot_and_record(make_txn(i, amount=2.5, channel=Channel.ONLINE, minutes=-10 + i))
    store.snapshot_and_record(make_txn(10, amount=500, minutes=-3))
    assert features_of(store, make_txn(11))["small_txn_count_1h"] == 4


def test_channel_and_mcc_features() -> None:
    f = features_of(InMemoryFeatureStore(), make_txn(channel=Channel.ATM, mcc=6051))
    assert f["is_atm"] == 1.0 and f["is_online"] == 0.0 and f["mcc_risk"] == 0.9


def test_snapshot_dataclass_defaults_are_empty() -> None:
    snap = CardSnapshot()
    assert snap.recent == () and snap.last_ts_ms is None and not snap.is_duplicate


def test_out_of_order_event_does_not_move_last_position_backwards() -> None:
    store = InMemoryFeatureStore()
    store.snapshot_and_record(make_txn(1, where=ANKARA, minutes=10))
    store.snapshot_and_record(make_txn(2, where=ISTANBUL, minutes=0))  # late arrival
    snap = store.snapshot_and_record(make_txn(3, minutes=20))
    assert (snap.last_lat, snap.last_lon) == ANKARA


def test_events_older_than_a_day_are_pruned() -> None:
    store = InMemoryFeatureStore()
    store.snapshot_and_record(make_txn(1, at=T0 - timedelta(days=3)))
    snap = store.snapshot_and_record(make_txn(2))
    assert snap.recent == ()
    assert snap.lifetime_count == 1  # lifetime stats survive pruning
