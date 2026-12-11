"""LightGBM scorer, trainer and model-card persistence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudshield.domain.features import FEATURE_NAMES, FeatureVector
from fraudshield.domain.policy import Thresholds

MODEL_FILE = "model.txt"
CARD_FILE = "model-card.json"
SEED = 42

PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 25,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,  # one thread: deterministic AND lowest latency for single-row prediction
    "verbosity": -1,
}
MAX_ROUNDS = 600
EARLY_STOPPING_ROUNDS = 40

FloatArray = npt.NDArray[np.float64]


class LightGBMModel:
    def __init__(self, booster: lgb.Booster, version: str, thresholds: Thresholds) -> None:
        self._booster = booster
        self.version = version
        self.thresholds = thresholds

    def score(self, features: FeatureVector) -> float:
        row = np.asarray([features.as_row()], dtype=np.float64)
        return float(self._booster.predict(row)[0])

    def score_matrix(self, x: FloatArray) -> FloatArray:
        return np.asarray(self._booster.predict(x), dtype=np.float64)

    def explain(self, features: FeatureVector) -> dict[str, float]:
        row = np.asarray([features.as_row()], dtype=np.float64)
        contrib = np.asarray(self._booster.predict(row, pred_contrib=True))[0]  # last column is the bias term
        return {name: float(c) for name, c in zip(FEATURE_NAMES, contrib[:-1], strict=True)}

    def feature_importance(self) -> dict[str, float]:
        gains = self._booster.feature_importance(importance_type="gain")
        total = float(sum(gains)) or 1.0
        return {name: float(g) / total for name, g in zip(FEATURE_NAMES, gains, strict=True)}

    def model_string(self) -> str:
        return str(self._booster.model_to_string())


@dataclass(frozen=True, slots=True)
class TrainResult:
    model: LightGBMModel
    best_iteration: int
    val_auc: float
    val_ap: float


def train(x_train: FloatArray, y_train: FloatArray, x_val: FloatArray, y_val: FloatArray) -> tuple[lgb.Booster, int]:
    d_train = lgb.Dataset(x_train, label=y_train, feature_name=list(FEATURE_NAMES))
    d_val = lgb.Dataset(x_val, label=y_val, reference=d_train)
    booster = lgb.train(
        PARAMS,
        d_train,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[d_val],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return booster, int(booster.best_iteration or booster.current_iteration())


def version_of(booster: lgb.Booster) -> str:
    digest = hashlib.sha256(booster.model_to_string().encode()).hexdigest()[:8]
    return f"lgbm-{digest}"


def auc_metrics(y: FloatArray, scores: FloatArray) -> tuple[float, float]:
    return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))


def save(model: LightGBMModel, card: dict[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MODEL_FILE).write_bytes(model.model_string().encode("utf-8"))  # bytes: no CRLF translation on Windows
    full = {
        **card,
        "version": model.version,
        "thresholds": {"review": model.thresholds.review, "decline": model.thresholds.decline},
    }
    (directory / CARD_FILE).write_bytes(json.dumps(full, indent=2, sort_keys=True).encode("utf-8"))


def load(directory: Path) -> LightGBMModel:
    card = json.loads((directory / CARD_FILE).read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(directory / MODEL_FILE))
    thresholds = Thresholds(review=card["thresholds"]["review"], decline=card["thresholds"]["decline"])
    return LightGBMModel(booster, card["version"], thresholds)
