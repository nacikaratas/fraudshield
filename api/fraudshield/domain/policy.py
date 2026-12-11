"""Hybrid decision policy: rules and ML score combine into approve / review / decline."""

from __future__ import annotations

from dataclasses import dataclass

from fraudshield.domain.rules import RuleHit, Severity
from fraudshield.domain.transaction import Decision

MIN_POSITIVES_FOR_THRESHOLD = 3  # do not trust a precision measured on one or two frauds


@dataclass(frozen=True, slots=True)
class Thresholds:
    review: float  # score at or above -> manual review
    decline: float  # score at or above -> automatic decline

    def __post_init__(self) -> None:
        if not 0.0 <= self.review <= self.decline <= 1.0:
            raise ValueError(f"need 0 <= review <= decline <= 1, got {self}")


@dataclass(frozen=True, slots=True)
class Outcome:
    decision: Decision
    reasons: tuple[str, ...]


def decide(score: float, hits: list[RuleHit], thresholds: Thresholds) -> Outcome:
    """Hard rule > model decline > soft rule / model review > approve. The strictest signal wins."""
    hard = [h.rule_id for h in hits if h.severity is Severity.HARD]
    soft = [h.rule_id for h in hits if h.severity is Severity.SOFT]
    if hard:
        return Outcome(Decision.DECLINE, tuple(hard))
    if score >= thresholds.decline:
        return Outcome(Decision.DECLINE, ("MODEL_SCORE_HIGH",))
    if soft or score >= thresholds.review:
        reasons = tuple(soft) + (("MODEL_SCORE_ELEVATED",) if score >= thresholds.review else ())
        return Outcome(Decision.REVIEW, reasons)
    return Outcome(Decision.APPROVE, ())


def pick_thresholds(
    scores: list[float], labels: list[int], *, decline_precision: float, review_budget: float
) -> Thresholds:
    """Derive thresholds from validation data instead of guessing.

    * decline = the lowest score whose cumulative precision ("of everything scored at least this high, how much is
      fraud?") is still >= ``decline_precision``. A wrong decline hurts a customer, so this bar is high.
    * review = enough additional transactions below the decline line to fill the analysts' capacity
      (``review_budget`` = share of ALL traffic the team can read). Queue capacity is a business constraint, not a
      statistical one, and it is what keeps the manual queue from exploding.
    """
    ordered = sorted(zip(scores, labels, strict=True), reverse=True)
    if sum(labels) == 0:
        return Thresholds(review=0.5, decline=0.9)
    tp = fp = 0
    decline = 1.0
    declined = 0
    for rank, (score, label) in enumerate(ordered, start=1):
        if label:
            tp += 1
        else:
            fp += 1
        if tp >= MIN_POSITIVES_FOR_THRESHOLD and tp / (tp + fp) >= decline_precision:
            decline = score
            declined = rank
    review_rank = min(len(ordered), declined + max(1, int(review_budget * len(ordered))))
    review = ordered[review_rank - 1][0]
    return Thresholds(review=min(review, decline), decline=decline)
