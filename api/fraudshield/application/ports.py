"""Ports: what the application needs from the outside world. Infrastructure implements them."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from fraudshield.domain.features import CardSnapshot, FeatureVector
from fraudshield.domain.rules import RuleHit
from fraudshield.domain.transaction import Decision, Transaction


class FeatureStore(Protocol):
    def snapshot_and_record(self, txn: Transaction) -> CardSnapshot:
        """Atomically return what we knew about the card BEFORE ``txn`` and record ``txn`` (idempotent per txn_id)."""
        ...

    def reset(self) -> None: ...


class Model(Protocol):
    version: str

    def score(self, features: FeatureVector) -> float:
        """Fraud probability in [0, 1]."""
        ...

    def explain(self, features: FeatureVector) -> dict[str, float]:
        """Per-feature contribution to the log-odds (TreeSHAP). Positive pushes towards fraud."""
        ...


@dataclass(frozen=True, slots=True)
class Scored:
    txn: Transaction
    decision: Decision
    score: float
    reasons: tuple[str, ...]
    rule_hits: tuple[RuleHit, ...]
    features: dict[str, float]
    contributions: dict[str, float]
    model_version: str
    latency_ms: float
    duplicate: bool = False


@dataclass(frozen=True, slots=True)
class CaseView:
    case_id: int
    txn_id: str
    status: str
    priority: float
    decision: str
    score: float
    reasons: list[str]
    features: dict[str, float]
    contributions: dict[str, float]
    rule_hits: list[dict[str, str]]
    model_version: str
    txn: dict[str, Any]
    summary: str | None
    summary_source: str | None
    analyst: str | None
    analyst_note: str | None
    created_at: datetime
    resolved_at: datetime | None
    version: int
    history: list[dict[str, Any]] = field(default_factory=list)


class DecisionRepository(Protocol):
    def save(self, scored: Scored) -> bool:
        """Persist transaction + decision (+ a review case via DB trigger). False if txn_id already existed."""
        ...

    def get_decision(self, txn_id: str) -> Scored | None: ...


class CaseSummarizer(Protocol):
    def summarize(self, case: CaseView) -> tuple[str, str]:
        """Return (text, source) where source says who wrote it: "template" or "llm"."""
        ...
