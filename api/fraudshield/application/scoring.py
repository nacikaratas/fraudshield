"""The hot path: transaction in, decision out. No framework, no I/O beyond the ports."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

from fraudshield.application.ports import DecisionRepository, FeatureStore, Model, Scored
from fraudshield.domain.features import compute_features
from fraudshield.domain.policy import Thresholds, decide
from fraudshield.domain.rules import DEFAULT_RULES, Rule, evaluate_rules
from fraudshield.domain.transaction import Decision, Transaction, validate

LATENCY_BUDGET_MS = 50.0


class ScoringService:
    def __init__(
        self,
        store: FeatureStore,
        model: Model,
        repo: DecisionRepository,
        thresholds: Thresholds,
        rules: tuple[Rule, ...] = DEFAULT_RULES,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._store = store
        self._model = model
        self._repo = repo
        self._thresholds = thresholds
        self._rules = rules
        self._clock = clock

    def score(self, txn: Transaction) -> Scored:
        started = self._clock()
        validate(txn)
        snapshot = self._store.snapshot_and_record(txn)
        if snapshot.is_duplicate:
            # At-least-once delivery: this transaction was already processed. Return the stored verdict untouched.
            existing = self._repo.get_decision(txn.txn_id)
            if existing is not None:
                return replace(existing, duplicate=True)
        features = compute_features(txn, snapshot)
        probability = self._model.score(features)
        hits = evaluate_rules(txn, features, self._rules)
        outcome = decide(probability, hits, self._thresholds)
        contributions = self._model.explain(features) if outcome.decision is not Decision.APPROVE else {}
        scored = Scored(
            txn=txn,
            decision=outcome.decision,
            score=probability,
            reasons=outcome.reasons,
            rule_hits=tuple(hits),
            features=features.values,
            contributions=contributions,
            model_version=self._model.version,
            latency_ms=(self._clock() - started)
            * 1000.0,  # decision latency: features + model + rules (persistence excluded)
        )
        self._repo.save(scored)
        return scored
