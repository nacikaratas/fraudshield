from __future__ import annotations

from dataclasses import replace

import pytest

from fraudshield.application.ports import Scored
from fraudshield.application.scoring import ScoringService
from fraudshield.domain.features import FeatureVector
from fraudshield.domain.policy import Thresholds
from fraudshield.domain.transaction import Channel, Decision, InvalidTransaction
from fraudshield.infrastructure.memory_features import InMemoryFeatureStore
from tests.helpers import make_txn


class FixedModel:
    version = "fixed-1"

    def __init__(self, p: float) -> None:
        self.p = p
        self.explained = 0

    def score(self, features: FeatureVector) -> float:
        return self.p

    def explain(self, features: FeatureVector) -> dict[str, float]:
        self.explained += 1
        return {"amount": 1.0}


class MemoryRepo:
    def __init__(self) -> None:
        self.rows: dict[str, Scored] = {}
        self.saves = 0

    def save(self, scored: Scored) -> bool:
        self.saves += 1
        new = scored.txn.txn_id not in self.rows
        self.rows.setdefault(scored.txn.txn_id, scored)
        return new

    def get_decision(self, txn_id: str) -> Scored | None:
        return self.rows.get(txn_id)


def service(p: float, repo: MemoryRepo | None = None, clock=None):  # type: ignore[no-untyped-def]
    model = FixedModel(p)
    kwargs = {"clock": clock} if clock else {}
    return ScoringService(InMemoryFeatureStore(), model, repo or MemoryRepo(), Thresholds(0.3, 0.8), **kwargs), model


def test_low_score_is_approved_without_computing_explanations() -> None:
    svc, model = service(0.01)
    result = svc.score(make_txn())
    assert result.decision is Decision.APPROVE and result.reasons == ()
    assert model.explained == 0 and result.contributions == {}


def test_high_score_declines_and_explains() -> None:
    svc, model = service(0.95)
    result = svc.score(make_txn())
    assert result.decision is Decision.DECLINE and result.reasons == ("MODEL_SCORE_HIGH",)
    assert result.contributions == {"amount": 1.0} and model.explained == 1


def test_mid_score_goes_to_review() -> None:
    assert service(0.5)[0].score(make_txn()).decision is Decision.REVIEW


def test_hard_rule_declines_even_when_the_model_is_calm() -> None:
    svc, _ = service(0.0)
    for i in range(6):
        svc.score(make_txn(i, amount=2.0, channel=Channel.ONLINE, minutes=-20 + i))
    result = svc.score(make_txn(99, amount=3.0, channel=Channel.ONLINE))
    assert result.decision is Decision.DECLINE
    assert "R03_CARD_TESTING" in result.reasons


def test_decision_is_persisted_once_and_redelivery_returns_the_stored_verdict() -> None:
    repo = MemoryRepo()
    svc, _ = service(0.5, repo)
    first = svc.score(make_txn(txn_id="same"))
    again = svc.score(make_txn(txn_id="same"))
    assert again.duplicate and not first.duplicate
    assert again.decision is first.decision and again.score == first.score
    assert repo.saves == 1


def test_invalid_transaction_never_touches_the_feature_store_or_repo() -> None:
    repo = MemoryRepo()
    svc, _ = service(0.5, repo)
    with pytest.raises(InvalidTransaction):
        svc.score(replace(make_txn(), amount=-1))
    assert repo.saves == 0


def test_latency_is_measured_with_the_injected_clock() -> None:
    ticks = iter([10.0, 10.0123])
    svc, _ = service(0.01, clock=lambda: next(ticks))
    assert svc.score(make_txn()).latency_ms == pytest.approx(12.3, abs=0.01)
