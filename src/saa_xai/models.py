from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier


@dataclass
class BinaryModel:
    estimator: object
    name: str
    runtime: Any | None = field(default=None, repr=False)
    last_fallback_reason: str | None = field(default=None, init=False)
    fallback_count: int = field(default=0, init=False)
    fallback_reasons: list[str] = field(default_factory=list, init=False, repr=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryModel":
        self.estimator.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def attach_runtime(self, runtime: Any) -> "BinaryModel":
        self.runtime = runtime
        return self

    def _cuda_logistic_proba(self, X: np.ndarray) -> np.ndarray:
        import torch
        if not isinstance(self.estimator, LogisticRegression):
            raise TypeError("CUDA-native path is implemented for logistic regression only")
        dtype = torch.float64 if getattr(self.runtime, "dtype", "float64") == "float64" else torch.float32
        coef = torch.as_tensor(self.estimator.coef_[0], dtype=dtype, device=self.runtime.device)
        intercept = torch.as_tensor(float(self.estimator.intercept_[0]), dtype=dtype, device=self.runtime.device)
        chunks = []
        batch = int(getattr(self.runtime, "max_batch_size", 8192))
        minimum = int(getattr(self.runtime, "min_batch_size", 128))
        start = 0
        while start < X.shape[0]:
            end = min(X.shape[0], start + batch)
            try:
                tensor = torch.as_tensor(X[start:end], dtype=dtype, device=self.runtime.device)
                positive = torch.sigmoid(tensor @ coef + intercept)
                chunks.append(positive.detach().cpu().numpy())
                start = end
            except RuntimeError as error:
                message = str(error).lower()
                if "out of memory" in message and batch > minimum:
                    batch = max(minimum, batch // 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
        positive = np.concatenate(chunks) if chunks else np.empty(0, dtype=float)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if (
            self.runtime is not None
            and getattr(self.runtime, "use_cuda", False)
            and isinstance(self.estimator, LogisticRegression)
        ):
            try:
                return np.asarray(self._cuda_logistic_proba(X), dtype=float)
            except Exception as error:
                if not getattr(self.runtime, "allow_cpu_fallback", True):
                    raise
                reason = f"cuda_prediction_fallback:{type(error).__name__}"
                self.last_fallback_reason = reason
                self.fallback_count += 1
                if reason not in self.fallback_reasons:
                    self.fallback_reasons.append(reason)
        if hasattr(self.estimator, "predict_proba"):
            return np.asarray(self.estimator.predict_proba(X), dtype=float)
        if hasattr(self.estimator, "decision_function"):
            score = np.asarray(self.estimator.decision_function(X), dtype=float)
            positive = 1.0 / (1.0 + np.exp(-score))
            return np.column_stack([1.0 - positive, positive])
        pred = np.asarray(self.estimator.predict(X), dtype=int)
        return np.column_stack([1 - pred, pred]).astype(float)

    def provider_manifest(self) -> dict[str, Any]:
        cuda_eligible = isinstance(self.estimator, LogisticRegression)
        cuda_requested_active = self.runtime is not None and getattr(self.runtime, "use_cuda", False) and cuda_eligible
        if cuda_requested_active and self.last_fallback_reason is None:
            active = "cuda_torch_logistic"
        elif cuda_requested_active:
            active = "cpu_sklearn_fallback"
        else:
            active = "cpu_sklearn"
        return {
            "model": self.name,
            "cuda_eligible": cuda_eligible,
            "active_provider": active,
            "last_fallback_reason": self.last_fallback_reason,
            "fallback_count": int(self.fallback_count),
            "fallback_reasons": "|".join(self.fallback_reasons),
        }


def make_model(name: str, seed: int) -> BinaryModel:
    key = name.lower()
    if key in {"logistic", "lr"}:
        estimator = LogisticRegression(max_iter=3000, random_state=seed)
        return BinaryModel(estimator, "logistic")
    if key in {"random_forest", "rf"}:
        estimator = RandomForestClassifier(n_estimators=160, random_state=seed, n_jobs=1)
        return BinaryModel(estimator, "random_forest")
    if key in {"hist_gb", "hgb"}:
        estimator = HistGradientBoostingClassifier(random_state=seed)
        return BinaryModel(estimator, "hist_gb")
    raise KeyError(f"Unknown model: {name}")
