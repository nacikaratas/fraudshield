"""Composition-level training job: generate -> replay -> split by time -> train -> pick thresholds -> evaluate -> save."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from fraudshield.application.training import (
    DECLINE_PRECISION_TARGET,
    REVIEW_BUDGET,
    build_dataset,
    policy_report,
    time_split,
)
from fraudshield.domain.features import FEATURE_NAMES
from fraudshield.domain.generator import generate
from fraudshield.domain.policy import Thresholds, pick_thresholds
from fraudshield.infrastructure import lightgbm_model as lgbm
from fraudshield.infrastructure.memory_features import InMemoryFeatureStore


def run(out_dir: Path, *, seed: int = 7, cards: int = 3000, days: int = 30) -> dict[str, Any]:
    labeled = generate(seed=seed, cards=cards, days=days)
    ds = build_dataset(labeled, InMemoryFeatureStore())
    train, val, test = time_split(ds)
    booster, best_iter = lgbm.train(train.x, train.y, val.x, val.y)

    probe = lgbm.LightGBMModel(booster, lgbm.version_of(booster), Thresholds(0.5, 0.9))
    val_scores = probe.score_matrix(val.x)
    thresholds = pick_thresholds(
        val_scores.tolist(),
        [int(v) for v in val.y],
        decline_precision=DECLINE_PRECISION_TARGET,
        review_budget=REVIEW_BUDGET,
    )
    model = lgbm.LightGBMModel(booster, probe.version, thresholds)
    test_scores = model.score_matrix(test.x)
    auc, ap = lgbm.auc_metrics(test.y, test_scores)

    card: dict[str, Any] = {
        "model": "LightGBM gradient boosted trees (binary logloss)",
        "intended_use": "Score card transactions in real time; output feeds a hybrid rules + model policy. Not a credit decision.",
        "training_data": {
            "source": "fraudshield.domain.generator (synthetic, deterministic)",
            "seed": seed,
            "cards": cards,
            "days": days,
            "rows": {"train": len(train.y), "validation": len(val.y), "test": len(test.y)},
            "fraud_rate": {
                "train": float(train.y.mean()),
                "validation": float(val.y.mean()),
                "test": float(test.y.mean()),
            },
            "split": "chronological 60/20/20 (no shuffling: the model never sees the future)",
        },
        "features": list(FEATURE_NAMES),
        "best_iteration": best_iter,
        "thresholds_selection": {
            "decline": f"lowest validation score with cumulative precision >= {DECLINE_PRECISION_TARGET}",
            "review": f"fills the analyst capacity: {REVIEW_BUDGET:.0%} of all traffic below the decline line",
        },
        "test_metrics": {
            "roc_auc": auc,
            "pr_auc": ap,
            "base_rate": float(np.mean(test.y)),
            "policies": {
                "rules_only": policy_report(test, test_scores, thresholds, use_rules=True, use_model=False),
                "model_only": policy_report(test, test_scores, thresholds, use_rules=False, use_model=True),
                "hybrid": policy_report(test, test_scores, thresholds, use_rules=True, use_model=True),
            },
        },
        "feature_importance_gain": dict(sorted(model.feature_importance().items(), key=lambda kv: -kv[1])),
        "limitations": [
            "Trained on synthetic data: absolute numbers are a harness check, not a claim about real-world fraud.",
            "Stealth fraud (moderate amount, new online merchant, home country) is deliberately hard; see per-scenario recall.",
            "No label feedback loop is wired into training yet (analyst decisions are stored for it).",
        ],
    }
    lgbm.save(model, card, out_dir)
    return {
        **card,
        "version": model.version,
        "thresholds": {"review": thresholds.review, "decline": thresholds.decline},
    }


def main(argv: list[str]) -> int:
    out = Path(argv[0]) if argv else Path("models")
    card = run(out)
    hybrid = card["test_metrics"]["policies"]["hybrid"]
    print(
        f"model {card['version']}  ROC-AUC {card['test_metrics']['roc_auc']:.4f}  PR-AUC {card['test_metrics']['pr_auc']:.4f}"
    )
    print(
        f"hybrid: recall(flagged) {hybrid['recall_flagged']:.3f}  precision(declined) {hybrid['precision_declined']:.3f}  review rate {hybrid['review_rate']:.4f}"
    )
    print(f"thresholds: review {card['thresholds']['review']:.4f}  decline {card['thresholds']['decline']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
