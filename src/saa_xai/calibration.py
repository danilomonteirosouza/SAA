from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _clip_probability(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-8, 1.0 - 1e-8)


def logit(p: np.ndarray) -> np.ndarray:
    p = _clip_probability(p)
    return np.log(p / (1.0 - p))


class ProbabilityCalibrator:
    def fit(self, raw_probability: np.ndarray, failure: np.ndarray) -> "ProbabilityCalibrator":
        raise NotImplementedError

    def transform(self, raw_probability: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class IdentityCalibrator(ProbabilityCalibrator):
    def fit(self, raw_probability, failure):
        return self

    def transform(self, raw_probability):
        return np.clip(np.asarray(raw_probability, dtype=float), 0.0, 1.0)


class PlattCalibrator(ProbabilityCalibrator):
    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self._model: LogisticRegression | None = None
        self._constant: float | None = None

    def fit(self, raw_probability, failure):
        raw = np.asarray(raw_probability, dtype=float)
        y = np.asarray(failure, dtype=int)
        if raw.shape != y.shape:
            raise ValueError("Calibration arrays must have equal shape")
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError("Calibration requires a non-empty one-dimensional sample")
        if np.any(~np.isfinite(raw)) or np.any(~np.isin(y,[0,1])):
            raise ValueError("Calibration inputs must be finite with binary labels")
        classes = np.unique(y)
        if classes.size == 1:
            self._constant = float(classes[0])
            self._model = None
            return self
        self._constant = None
        self._model = LogisticRegression(max_iter=3000, random_state=self.seed)
        self._model.fit(logit(raw).reshape(-1, 1), y)
        return self

    def transform(self, raw_probability):
        raw = np.asarray(raw_probability, dtype=float)
        if self._constant is not None:
            return np.full(raw.shape, self._constant, dtype=float)
        if self._model is None:
            raise RuntimeError("Calibrator is not fitted")
        result = self._model.predict_proba(logit(raw).reshape(-1, 1))[:, 1]
        return np.clip(result, 0.0, 1.0)


class IsotonicCalibrator(ProbabilityCalibrator):
    def __init__(self):
        self._model: IsotonicRegression | None = None
        self._constant: float | None = None

    def fit(self, raw_probability, failure):
        raw = np.asarray(raw_probability, dtype=float)
        y = np.asarray(failure, dtype=int)
        if raw.shape != y.shape:
            raise ValueError("Calibration arrays must have equal shape")
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError("Calibration requires a non-empty one-dimensional sample")
        if np.any(~np.isfinite(raw)) or np.any(~np.isin(y,[0,1])):
            raise ValueError("Calibration inputs must be finite with binary labels")
        classes = np.unique(y)
        if classes.size == 1:
            self._constant = float(classes[0])
            self._model = None
            return self
        self._constant = None
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._model.fit(raw, y)
        return self

    def transform(self, raw_probability):
        raw = np.asarray(raw_probability, dtype=float)
        if self._constant is not None:
            return np.full(raw.shape, self._constant, dtype=float)
        if self._model is None:
            raise RuntimeError("Calibrator is not fitted")
        return np.clip(np.asarray(self._model.predict(raw), dtype=float), 0.0, 1.0)


def make_calibrator(name: str, seed: int = 0) -> ProbabilityCalibrator:
    key = name.lower()
    if key == "identity":
        return IdentityCalibrator()
    if key == "platt":
        return PlattCalibrator(seed=seed)
    if key == "isotonic":
        return IsotonicCalibrator()
    raise KeyError(f"Unknown calibrator: {name}")


def brier_score(probability: np.ndarray, failure: np.ndarray) -> float:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(failure, dtype=float)
    if p.shape != y.shape or p.ndim != 1 or p.size == 0:
        raise ValueError("Brier score requires equal non-empty one-dimensional arrays")
    if np.any(~np.isfinite(p)) or np.any(~np.isin(y,[0.0,1.0])):
        raise ValueError("Brier inputs must be finite probabilities and binary labels")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Probabilities must lie in [0,1]")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probability: np.ndarray, failure: np.ndarray, *, bins: int = 10) -> float:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(failure, dtype=float)
    if p.shape != y.shape:
        raise ValueError("Arrays must have equal shape")
    if bins < 1:
        raise ValueError("bins must be positive")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = p.size
    if total == 0:
        return float("nan")
    if np.any(~np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)) or np.any(~np.isin(y,[0.0,1.0])):
        raise ValueError("ECE inputs must be finite probabilities in [0,1] with binary labels")
    ece = 0.0
    for index in range(bins):
        left, right = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        count = int(mask.sum())
        if count:
            ece += (count / total) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)
