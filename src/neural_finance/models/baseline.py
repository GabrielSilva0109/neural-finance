"""Baseline: LightGBM multiclasse (desce, nada, sobe) sobre as features da barra atual."""

from __future__ import annotations

from typing import Any

import numpy as np

CLASSES = np.array([-1, 0, 1])

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 500,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}


class Baseline:
    def __init__(self, params: dict[str, Any] | None = None, seed: int = 0) -> None:
        import lightgbm as lgb

        self.model = lgb.LGBMClassifier(**{**DEFAULT_PARAMS, **(params or {})}, random_state=seed)

    def fit(self, x: np.ndarray, y: np.ndarray) -> Baseline:
        self.model.fit(x, np.searchsorted(CLASSES, y))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Colunas: P(desce), P(nada), P(sobe). Classe ausente no treino fica com 0."""
        proba = self.model.predict_proba(x)
        out = np.zeros((len(x), len(CLASSES)))
        out[:, self.model.classes_] = proba
        return out
