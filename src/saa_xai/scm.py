from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LinearGaussianSCM:
    """Acyclic linear structural causal model with known structural equations.

    Features must be ordered topologically. ``weights[j, k]`` is the effect of
    parent k on child j and must be zero for k >= j. The model is used only as
    an independent interventional oracle in the synthetic/semi-synthetic arm.
    """

    weights: np.ndarray
    intercept: np.ndarray
    noise_std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=float)
        intercept = np.asarray(self.intercept, dtype=float)
        noise_std = np.asarray(self.noise_std, dtype=float)
        lower = np.asarray(self.lower, dtype=float)
        upper = np.asarray(self.upper, dtype=float)
        d = intercept.size
        if weights.shape != (d, d):
            raise ValueError("weights must be square and match intercept")
        if noise_std.shape != (d,) or lower.shape != (d,) or upper.shape != (d,):
            raise ValueError("SCM vectors must have equal dimension")
        if np.any(np.triu(weights, k=0) != 0.0):
            raise ValueError("weights must encode a strict lower-triangular DAG")
        if np.any(noise_std <= 0):
            raise ValueError("noise_std must be positive")
        if np.any(lower >= upper):
            raise ValueError("Invalid bounds")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "intercept", intercept)
        object.__setattr__(self, "noise_std", noise_std)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def dimension(self) -> int:
        return int(self.intercept.size)

    def sample(self, n: int, rng: np.random.Generator, *, exogenous_shift: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        shift = np.zeros(self.dimension) if exogenous_shift is None else np.asarray(exogenous_shift, dtype=float)
        if shift.shape != (self.dimension,):
            raise ValueError("exogenous_shift has wrong shape")
        u = rng.normal(loc=shift, scale=self.noise_std, size=(n, self.dimension))
        X = np.zeros_like(u)
        for j in range(self.dimension):
            parent_effect = X @ self.weights[j]
            X[:, j] = self.intercept[j] + parent_effect + u[:, j]
        return X, u

    def infer_exogenous(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,):
            raise ValueError("x has wrong shape")
        u = np.zeros(self.dimension, dtype=float)
        for j in range(self.dimension):
            u[j] = x[j] - self.intercept[j] - float(np.dot(self.weights[j], x))
        return u

    def counterfactual(self, x: np.ndarray, intervention: dict[int, float], *, execution_noise: np.ndarray | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        u = self.infer_exogenous(x)
        noise = np.zeros(self.dimension, dtype=float) if execution_noise is None else np.asarray(execution_noise, dtype=float)
        if noise.shape != (self.dimension,):
            raise ValueError("execution_noise has wrong shape")
        result = np.zeros(self.dimension, dtype=float)
        for j in range(self.dimension):
            if j in intervention:
                result[j] = float(intervention[j]) + noise[j]
            else:
                result[j] = self.intercept[j] + float(np.dot(self.weights[j], result)) + u[j]
        return result


    def counterfactual_batch(
        self,
        x: np.ndarray,
        intervention: dict[int, float],
        *,
        execution_noise: np.ndarray,
        runtime=None,
        telemetry: dict | None = None,
    ) -> np.ndarray:
        """Vectorized counterfactual simulation for one factual point.

        ``execution_noise`` has shape ``(n, d)``.  The equations are identical
        to :meth:`counterfactual`; only the Monte-Carlo axis is batched.  When
        a CUDA runtime is active, the same triangular SCM equations are executed
        with Torch tensors.  Any allowed CUDA failure falls back to NumPy and is
        recorded in ``telemetry``.
        """
        x = np.asarray(x, dtype=float)
        noise = np.asarray(execution_noise, dtype=float)
        if x.shape != (self.dimension,):
            raise ValueError("x has wrong shape")
        if noise.ndim != 2 or noise.shape[1] != self.dimension:
            raise ValueError("execution_noise must have shape (n, dimension)")
        if not np.all(np.isfinite(noise)):
            raise ValueError("execution_noise must be finite")
        n = noise.shape[0]
        if n == 0:
            return np.empty((0, self.dimension), dtype=float)
        u = self.infer_exogenous(x)

        if runtime is not None and getattr(runtime, "use_cuda", False):
            try:
                import torch
                dtype = torch.float64 if getattr(runtime, "dtype", "float64") == "float64" else torch.float32
                device = getattr(runtime, "device", "cuda:0")
                w = torch.as_tensor(self.weights, dtype=dtype, device=device)
                b = torch.as_tensor(self.intercept, dtype=dtype, device=device)
                ut = torch.as_tensor(u, dtype=dtype, device=device)
                nt = torch.as_tensor(noise, dtype=dtype, device=device)
                result = torch.zeros((n, self.dimension), dtype=dtype, device=device)
                for j in range(self.dimension):
                    if j in intervention:
                        result[:, j] = float(intervention[j]) + nt[:, j]
                    else:
                        result[:, j] = b[j] + result @ w[j] + ut[j]
                if telemetry is not None:
                    telemetry["scm_provider"] = "cuda_torch_vectorized"
                return result.detach().cpu().numpy().astype(float, copy=False)
            except Exception as error:
                if runtime is not None and not getattr(runtime, "allow_cpu_fallback", True):
                    raise
                if telemetry is not None:
                    telemetry["scm_fallback_count"] = int(telemetry.get("scm_fallback_count", 0)) + 1
                    telemetry["scm_last_fallback_reason"] = f"cuda_scm_fallback:{type(error).__name__}"

        result = np.zeros((n, self.dimension), dtype=float)
        for j in range(self.dimension):
            if j in intervention:
                result[:, j] = float(intervention[j]) + noise[:, j]
            else:
                result[:, j] = self.intercept[j] + result @ self.weights[j] + u[j]
        if telemetry is not None:
            telemetry.setdefault("scm_provider", "numpy_vectorized")
        return result

    def is_valid_batch(self, X: np.ndarray, *, atol: float = 1e-9) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.dimension:
            raise ValueError("X has wrong shape")
        return np.all((X >= self.lower[None, :] - atol) & (X <= self.upper[None, :] + atol), axis=1)

    def is_valid(self, x: np.ndarray, *, atol: float = 1e-9) -> bool:
        x = np.asarray(x, dtype=float)
        return bool(np.all(x >= self.lower - atol) and np.all(x <= self.upper + atol))
