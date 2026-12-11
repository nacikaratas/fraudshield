from __future__ import annotations

import pytest

from fraudshield.domain.features import CardSnapshot, PastTxn, compute_features
from fraudshield.domain.policy import Thresholds, decide, pick_thresholds
from fraudshield.domain.rules import RuleHit, Severity, evaluate_rules
from fraudshield.domain.transaction import Channel, Decision, InvalidTransaction, validate
from tests.helpers import BERLIN, ISTANBUL, T0, make_txn


def hits_for(txn, snap: CardSnapshot) -> set[str]:  # type: ignore[no-untyped-def]
    return {h.rule_id for h in evaluate_rules(txn, compute_features(txn, snap))}


def burst(n: int, amount: float = 50.0, merchant_prefix: str = "m") -> tuple[PastTxn, ...]:
    return tuple(
        PastTxn(int(T0.timestamp() * 1000) - 60_000 * (n - i), amount, f"{merchant_prefix}{i}") for i in range(n)
    )


def test_quiet_card_triggers_nothing() -> None:
    assert hits_for(make_txn(), CardSnapshot()) == set()


def test_velocity_rules_have_two_levels() -> None:
    assert hits_for(make_txn(), CardSnapshot(recent=burst(8))) == {"R02_VELOCITY_HIGH"}
    assert hits_for(make_txn(), CardSnapshot(recent=burst(15))) == {"R01_VELOCITY_EXTREME"}


def test_card_testing_needs_tiny_online_charges() -> None:
    tiny = burst(6, amount=2.0)
    assert "R03_CARD_TESTING" in hits_for(make_txn(channel=Channel.ONLINE), CardSnapshot(recent=tiny))
    assert "R03_CARD_TESTING" not in hits_for(make_txn(channel=Channel.POS), CardSnapshot(recent=tiny))


def test_impossible_travel_levels() -> None:
    last = int(T0.timestamp() * 1000) - 30 * 60_000
    snap = CardSnapshot(
        last_ts_ms=last, last_lat=ISTANBUL[0], last_lon=ISTANBUL[1], lifetime_count=1, lifetime_mean_amount=100
    )
    assert "R04_IMPOSSIBLE_TRAVEL" in hits_for(make_txn(where=BERLIN, country="DE"), snap)
    slower = CardSnapshot(
        last_ts_ms=int(T0.timestamp() * 1000) - 90 * 60_000, last_lat=ISTANBUL[0], last_lon=ISTANBUL[1]
    )
    assert "R05_FAST_TRAVEL" in hits_for(make_txn(where=BERLIN, country="DE"), slower)  # ~1160 km/h
    assert hits_for(
        make_txn(where=BERLIN, country="DE"),
        CardSnapshot(last_ts_ms=int(T0.timestamp() * 1000) - 6 * 3_600_000, last_lat=ISTANBUL[0], last_lon=ISTANBUL[1]),
    ) <= {"R07_NIGHT_FOREIGN_HIGH"}


def test_amount_spike_needs_ratio_and_absolute_floor() -> None:
    snap = CardSnapshot(lifetime_count=10, lifetime_mean_amount=100.0)
    assert "R06_AMOUNT_SPIKE" in hits_for(make_txn(amount=1500), snap)
    assert "R06_AMOUNT_SPIKE" not in hits_for(make_txn(amount=900), snap)  # 9x but below the floor
    cheap = CardSnapshot(lifetime_count=10, lifetime_mean_amount=10.0)
    assert "R06_AMOUNT_SPIKE" not in hits_for(make_txn(amount=500), cheap)  # 50x but pocket money


def test_night_foreign_high_value() -> None:
    txn = make_txn(amount=3000, at=T0.replace(hour=23), country="DE", where=BERLIN)
    assert "R07_NIGHT_FOREIGN_HIGH" in hits_for(txn, CardSnapshot())
    assert "R07_NIGHT_FOREIGN_HIGH" not in hits_for(make_txn(amount=3000, country="DE", where=BERLIN), CardSnapshot())


T = Thresholds(review=0.3, decline=0.8)
HARD = RuleHit("RX", "hard", Severity.HARD)
SOFT = RuleHit("RY", "soft", Severity.SOFT)


@pytest.mark.parametrize(
    ("score", "hits", "expected"),
    [
        (0.01, [], Decision.APPROVE),
        (0.30, [], Decision.REVIEW),
        (0.79, [], Decision.REVIEW),
        (0.80, [], Decision.DECLINE),
        (0.01, [SOFT], Decision.REVIEW),
        (0.01, [HARD], Decision.DECLINE),
        (0.99, [SOFT], Decision.DECLINE),
        (0.50, [HARD, SOFT], Decision.DECLINE),
    ],
)
def test_strictest_signal_wins(score: float, hits: list[RuleHit], expected: Decision) -> None:
    assert decide(score, hits, T).decision is expected


def test_every_non_approve_has_a_reason() -> None:
    for score, hits in [(0.9, []), (0.5, []), (0.0, [SOFT]), (0.0, [HARD])]:
        outcome = decide(score, hits, T)
        assert outcome.reasons, outcome


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError):
        Thresholds(review=0.9, decline=0.5)
    with pytest.raises(ValueError):
        Thresholds(review=-0.1, decline=0.5)


def test_pick_thresholds_from_validation_data() -> None:
    # 10 frauds scoring 0.9-0.99, then a noisy middle, then 1000 clean transactions
    scores = [0.9 + i / 100 for i in range(10)] + [0.6, 0.55, 0.5] + [0.01 * (i % 40) for i in range(1000)]
    labels = [1] * 10 + [1, 0, 1] + [0] * 1000
    th = pick_thresholds(scores, labels, decline_precision=0.95, review_budget=0.005)
    assert 0.5 <= th.decline <= 0.9
    assert th.review <= th.decline
    assert th.review >= 0.3  # the budget keeps the review queue small


def test_pick_thresholds_without_positives_falls_back() -> None:
    assert pick_thresholds([0.1, 0.2], [0, 0], decline_precision=0.9, review_budget=0.1) == Thresholds(0.5, 0.9)


def test_validate_rejects_poison() -> None:
    validate(make_txn())
    for bad in (make_txn(amount=0), make_txn(amount=-5), make_txn(txn_id="a|b"), make_txn(card="x|y")):
        with pytest.raises(InvalidTransaction):
            validate(bad)
    with pytest.raises(InvalidTransaction):
        validate(make_txn(where=(95.0, 10.0)))
