"""Offline training pipeline: replay history through the feature store, split by TIME, evaluate the whole policy.

Why replay instead of a SQL feature dump: the features are computed by the exact serving code
(``compute_features`` + a feature store), so training/serving skew is structurally impossible for the logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from fraudshield.application.ports import FeatureStore
from fraudshield.domain.features import FEATURE_NAMES, FeatureVector, compute_features
from fraudshield.domain.generator import LabeledTxn
from fraudshield.domain.policy import Thresholds, decide
from fraudshield.domain.rules import RuleHit, evaluate_rules
from fraudshield.domain.transaction import Decision

FloatArray = npt.NDArray[np.float64]
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2
DECLINE_PRECISION_TARGET = 0.95
REVIEW_BUDGET = 0.01  # analysts can read 1% of all traffic


@dataclass(frozen=True, slots=True)
class Dataset:
    x: FloatArray
    y: FloatArray
    scenarios: list[str | None]
    vectors: list[FeatureVector]
    rows: list[LabeledTxn]

    def slice(self, lo: int, hi: int) -> Dataset:
        return Dataset(self.x[lo:hi], self.y[lo:hi], self.scenarios[lo:hi], self.vectors[lo:hi], self.rows[lo:hi])


def build_dataset(labeled: list[LabeledTxn], store: FeatureStore) -> Dataset:
    vectors: list[FeatureVector] = []
    for item in sorted(labeled, key=lambda r: r.txn.ts):
        vectors.append(compute_features(item.txn, store.snapshot_and_record(item.txn)))
    ordered = sorted(labeled, key=lambda r: r.txn.ts)
    x = np.asarray([v.as_row() for v in vectors], dtype=np.float64).reshape(len(vectors), len(FEATURE_NAMES))
    y = np.asarray([1.0 if r.is_fraud else 0.0 for r in ordered], dtype=np.float64)
    return Dataset(x, y, [r.scenario for r in ordered], vectors, ordered)


def time_split(ds: Dataset) -> tuple[Dataset, Dataset, Dataset]:
    n = len(ds.y)
    a, b = int(n * TRAIN_FRACTION), int(n * (TRAIN_FRACTION + VAL_FRACTION))
    return ds.slice(0, a), ds.slice(a, b), ds.slice(b, n)


def policy_report(
    ds: Dataset, scores: FloatArray, thresholds: Thresholds, *, use_rules: bool, use_model: bool
) -> dict[str, Any]:
    """Run the real decision policy over a dataset and summarise it.

    ``use_rules`` / ``use_model`` switch a component off so the README can show what each one contributes.
    """
    off = Thresholds(review=1.0, decline=1.0)
    tp_review = tp_decline = fp_review = fp_decline = 0
    caught: dict[str, int] = {}
    total: dict[str, int] = {}
    positives = int(ds.y.sum())
    for item, vec, score in zip(ds.rows, ds.vectors, scores, strict=True):
        hits: list[RuleHit] = evaluate_rules(item.txn, vec) if use_rules else []
        outcome = decide(float(score) if use_model else 0.0, hits, thresholds if use_model else off)
        if item.is_fraud and item.scenario:
            total[item.scenario] = total.get(item.scenario, 0) + 1
        flagged = outcome.decision is not Decision.APPROVE
        if item.is_fraud:
            if flagged and item.scenario:
                caught[item.scenario] = caught.get(item.scenario, 0) + 1
            if outcome.decision is Decision.DECLINE:
                tp_decline += 1
            elif flagged:
                tp_review += 1
        elif outcome.decision is Decision.DECLINE:
            fp_decline += 1
        elif flagged:
            fp_review += 1
    flagged_total = tp_review + tp_decline + fp_review + fp_decline
    n = len(ds.rows)
    return {
        "transactions": n,
        "fraud": positives,
        "recall_flagged": (tp_review + tp_decline) / positives if positives else 0.0,
        "recall_declined": tp_decline / positives if positives else 0.0,
        "precision_declined": tp_decline / (tp_decline + fp_decline) if (tp_decline + fp_decline) else 1.0,
        "false_decline_rate": fp_decline / (n - positives) if n > positives else 0.0,
        "review_rate": (tp_review + fp_review) / n if n else 0.0,
        "flagged_rate": flagged_total / n if n else 0.0,
        "recall_by_scenario": {k: caught.get(k, 0) / v for k, v in sorted(total.items())},
    }
