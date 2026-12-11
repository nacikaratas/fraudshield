"""Deterministic rule engine. Rules are cheap, explainable and cover cases a model has not seen yet.

A *hard* rule alone is enough to decline; a *soft* rule only pushes a transaction to manual review.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from fraudshield.domain.features import FeatureVector
from fraudshield.domain.transaction import Transaction

VELOCITY_REVIEW_COUNT = 8
VELOCITY_DECLINE_COUNT = 15
CARD_TESTING_SMALL_COUNT = 5
IMPOSSIBLE_TRAVEL_REVIEW_KMH = 900.0  # faster than a commercial jet door to door
IMPOSSIBLE_TRAVEL_DECLINE_KMH = 1500.0
IMPOSSIBLE_TRAVEL_MIN_KM = 300.0
AMOUNT_SPIKE_RATIO = 8.0
AMOUNT_SPIKE_MIN_TRY = 1000.0
NIGHT_FOREIGN_MIN_TRY = 2000.0


class Severity(StrEnum):
    SOFT = "soft"  # -> review
    HARD = "hard"  # -> decline


@dataclass(frozen=True, slots=True)
class Rule:
    rule_id: str
    description: str
    severity: Severity
    predicate: Callable[[Transaction, FeatureVector], bool]


@dataclass(frozen=True, slots=True)
class RuleHit:
    rule_id: str
    description: str
    severity: Severity


def _velocity_decline(_: Transaction, f: FeatureVector) -> bool:
    return f.values["txn_count_1h"] >= VELOCITY_DECLINE_COUNT


def _velocity_review(_: Transaction, f: FeatureVector) -> bool:
    return VELOCITY_REVIEW_COUNT <= f.values["txn_count_1h"] < VELOCITY_DECLINE_COUNT


def _card_testing(txn: Transaction, f: FeatureVector) -> bool:
    return f.values["small_txn_count_1h"] >= CARD_TESTING_SMALL_COUNT and f.values["is_online"] == 1.0


def _travel_decline(_: Transaction, f: FeatureVector) -> bool:
    return (
        f.values["implied_speed_kmh"] >= IMPOSSIBLE_TRAVEL_DECLINE_KMH
        and f.values["distance_from_last_km"] >= IMPOSSIBLE_TRAVEL_MIN_KM
    )


def _travel_review(_: Transaction, f: FeatureVector) -> bool:
    return (
        IMPOSSIBLE_TRAVEL_REVIEW_KMH <= f.values["implied_speed_kmh"] < IMPOSSIBLE_TRAVEL_DECLINE_KMH
        and f.values["distance_from_last_km"] >= IMPOSSIBLE_TRAVEL_MIN_KM
    )


def _amount_spike(txn: Transaction, f: FeatureVector) -> bool:
    return f.values["amount_vs_avg_ratio"] >= AMOUNT_SPIKE_RATIO and txn.amount >= AMOUNT_SPIKE_MIN_TRY


def _night_foreign(txn: Transaction, f: FeatureVector) -> bool:
    return f.values["is_night"] == 1.0 and f.values["is_foreign"] == 1.0 and txn.amount >= NIGHT_FOREIGN_MIN_TRY


DEFAULT_RULES: tuple[Rule, ...] = (
    Rule(
        "R01_VELOCITY_EXTREME",
        f"{VELOCITY_DECLINE_COUNT}+ transactions on the card within one hour",
        Severity.HARD,
        _velocity_decline,
    ),
    Rule(
        "R02_VELOCITY_HIGH",
        f"{VELOCITY_REVIEW_COUNT}+ transactions on the card within one hour",
        Severity.SOFT,
        _velocity_review,
    ),
    Rule(
        "R03_CARD_TESTING",
        f"{CARD_TESTING_SMALL_COUNT}+ tiny online charges within one hour (card testing)",
        Severity.HARD,
        _card_testing,
    ),
    Rule("R04_IMPOSSIBLE_TRAVEL", "implied travel speed beyond any aircraft", Severity.HARD, _travel_decline),
    Rule("R05_FAST_TRAVEL", "implied travel speed above airliner speed", Severity.SOFT, _travel_review),
    Rule(
        "R06_AMOUNT_SPIKE", f"amount at least {AMOUNT_SPIKE_RATIO:g}x the card's average", Severity.SOFT, _amount_spike
    ),
    Rule("R07_NIGHT_FOREIGN_HIGH", "high-value foreign charge at night", Severity.SOFT, _night_foreign),
)


def evaluate_rules(txn: Transaction, features: FeatureVector, rules: tuple[Rule, ...] = DEFAULT_RULES) -> list[RuleHit]:
    return [RuleHit(r.rule_id, r.description, r.severity) for r in rules if r.predicate(txn, features)]
