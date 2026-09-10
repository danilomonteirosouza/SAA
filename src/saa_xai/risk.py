from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ActionabilityRiskModel:
    """Predicts probability that a candidate recourse is non-actionable."""

    def __init__(self, *, C: float = 1.0, seed: int = 0):
        if C <= 0:
            raise ValueError("C must be positive")
        self.C = float(C)
        self.seed = int(seed)
        self._pipeline: Pipeline | None = None
        self._constant: float | None = None

    def fit(self, X: np.ndarray, actionable: np.ndarray) -> "ActionabilityRiskModel":
        X = np.asarray(X, dtype=float)
        actionable = np.asarray(actionable, dtype=bool)
        if X.ndim != 2 or actionable.shape != (X.shape[0],):
            raise ValueError("Invalid training shapes")
        if X.shape[0] == 0:
            raise ValueError("Risk model requires at least one training row")
        if not np.all(np.isfinite(X)):
            raise ValueError("Risk features must be finite")
        failure = (~actionable).astype(int)
        classes = np.unique(failure)
        if classes.size == 1:
            self._constant = float(classes[0])
            self._pipeline = None
            return self
        self._constant = None
        self._pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed)),
        ])
        self._pipeline.fit(X, failure)
        return self

    def predict_failure_probability(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self._constant is not None:
            return np.full(X.shape[0], self._constant, dtype=float)
        if self._pipeline is None:
            raise RuntimeError("Risk model is not fitted")
        probability = np.asarray(self._pipeline.predict_proba(X)[:, 1], dtype=float)
        return np.clip(probability, 0.0, 1.0)
