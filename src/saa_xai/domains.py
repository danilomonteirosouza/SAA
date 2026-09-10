from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, load_iris, load_diabetes

from .scm import LinearGaussianSCM
from .types import ActionContext, FeatureConstraint


class Domain(Protocol):
    name: str
    feature_names: tuple[str, ...]
    scm: LinearGaussianSCM
    context: ActionContext
    domain_family: str
    oracle_kind: str

    def sample(self, n: int, rng: np.random.Generator, *, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class SyntheticDomain:
    name: str
    feature_names: tuple[str, ...]
    scm: LinearGaussianSCM
    context: ActionContext
    target_weights: np.ndarray
    target_bias: float
    target_kind: str = "linear"
    domain_family: str = "synthetic_scm"
    oracle_kind: str = "known_scm"

    def label(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        w = np.asarray(self.target_weights, dtype=float)
        score = X @ w + self.target_bias
        kind = self.target_kind
        if kind == "linear":
            pass
        elif kind == "interaction":
            score = score + 0.85 * np.tanh(X[:, 2] * X[:, 3]) + 0.45 * X[:, 4] * X[:, 5] - 0.30 * X[:, 1] ** 2
        elif kind == "threshold":
            score = score + 0.90 * (X[:, 3] > 0.35) - 0.85 * (X[:, 4] > 0.45) + 0.55 * np.tanh(X[:, 2] * X[:, 3])
        elif kind == "quadratic":
            score = score + 0.70 * X[:, 1] * X[:, 4] - 0.60 * X[:, 3] ** 2 + 0.45 * np.tanh(X[:, 2])
        elif kind == "oscillatory":
            score = score + 0.75 * np.sin(1.2 * X[:, 4]) + 0.65 * X[:, 1] * X[:, 2] - 0.35 * X[:, 2] ** 2
        elif kind == "piecewise":
            score = score + 0.95 * ((X[:, 2] > 0) & (X[:, 4] > 0)) - 0.80 * ((X[:, 1] < 0) & (X[:, 5] < 0)) + 0.45 * np.sin(X[:, 3] * X[:, 4])
        else:
            raise ValueError(f"Unknown target_kind: {kind}")
        return (score >= 0.0).astype(int)

    def sample(self, n: int, rng: np.random.Generator, *, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        if int(n) < 1:
            raise ValueError("n must be positive")
        exogenous_shift = np.full(len(self.feature_names), float(shift))
        if shift:
            # Shift is an explicit stress distribution and may leave the nominal
            # feasibility support; the oracle will record invalid post states.
            X, _ = self.scm.sample(int(n), rng, exogenous_shift=exogenous_shift)
        else:
            # ID factual cases must lie inside the declared domain support. Use
            # rejection sampling rather than clipping so SCM abduction stays exact.
            accepted=[]; remaining=int(n); attempts=0
            while remaining>0:
                attempts += 1
                if attempts>100:
                    raise RuntimeError("Unable to sample enough valid factual SCM states")
                draw=max(remaining, min(4*remaining, int(n)))
                batch,_=self.scm.sample(draw,rng,exogenous_shift=exogenous_shift)
                mask=np.all((batch>=self.scm.lower)&(batch<=self.scm.upper),axis=1)
                if np.any(mask):
                    take=batch[mask][:remaining]
                    accepted.append(take); remaining -= take.shape[0]
            X=np.vstack(accepted)
        y = self.label(X)
        return X, y


@dataclass(frozen=True)
class EmpiricalBenchmarkDomain:
    """Real-data stress benchmark with a structural-proxy oracle.

    These domains are real-distribution stress benchmarks only. Their structural
    proxy is fitted from predictor-train and is *not* causal ground truth. They
    do not support claims of human recourse/actionability external validity.
    Primary finite-sample causal claims are restricted to ``SyntheticDomain``
    blocks with known SCMs.
    """

    name: str
    feature_names: tuple[str, ...]
    scm: LinearGaussianSCM | None
    context: ActionContext | None
    X: np.ndarray
    y: np.ndarray
    shift_scale: np.ndarray | None
    domain_family: str = "real_distribution_stress"
    oracle_kind: str = "structural_proxy_not_causal_ground_truth"

    def sample(self, n: int, rng: np.random.Generator, *, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        n = int(n)
        if n < 1:
            raise ValueError("n must be positive")
        # Never bootstrap rows across experimental splits: duplicate source rows
        # would create train/calibration/test leakage.  If n exceeds the source
        # dataset, use every row once.
        take = min(n, self.X.shape[0])
        indices = rng.permutation(self.X.shape[0])[:take]
        X = self.X[indices].copy()
        y = self.y[indices].copy()
        if shift:
            X = self.shift_existing(X, float(shift))
        return X, y

    def shift_existing(self, X: np.ndarray, magnitude: float) -> np.ndarray:
        """Apply a scale-aware stress perturbation to already held-out rows.

        The structural proxy, bounds, context, and scale must have been fitted on
        predictor-train through :meth:`for_reference_data`.  The raw empirical
        domain object intentionally contains none of those learned quantities.
        """
        if self.scm is None or self.context is None or self.shift_scale is None:
            raise RuntimeError("Empirical stress domain must be fitted on predictor_train before structural use")
        X=np.asarray(X,dtype=float).copy()
        if X.ndim!=2 or X.shape[1]!=len(self.feature_names):
            raise ValueError("shift_existing has incompatible shape")
        mutable=np.asarray([c.mutable for c in self.context.constraints],dtype=bool)
        X[:,mutable] += float(magnitude)*self.shift_scale[mutable]
        return np.clip(X,self.scm.lower,self.scm.upper)

    def for_reference_data(self, X_train: np.ndarray) -> "EmpiricalBenchmarkDomain":
        """Fit structural-proxy oracle components on predictor-train only."""
        X_train=np.asarray(X_train,dtype=float)
        scm = _fit_proxy_scm(X_train)
        context = _empirical_context(self.feature_names, scm.lower, scm.upper)
        q75,q25=np.percentile(X_train,[75,25],axis=0); iqr=q75-q25
        std=np.std(X_train,axis=0,ddof=1)
        shift_scale=np.where(iqr>1e-9,iqr,np.where(std>1e-9,std,1.0))
        return EmpiricalBenchmarkDomain(self.name, self.feature_names, scm, context, self.X, self.y, shift_scale)


def _make_synthetic(
    name: str,
    names: tuple[str, ...],
    edges: dict[tuple[int, int], float],
    target_weights: np.ndarray,
    target_bias: float,
    immutable: set[int],
    directions: dict[int, str],
    costs: np.ndarray,
    budget: float,
    noise_scale: float,
    intercept: np.ndarray | None = None,
    noise_std: np.ndarray | None = None,
    target_kind: str = "linear",
) -> SyntheticDomain:
    d = len(names)
    weights = np.zeros((d, d), dtype=float)
    for (child, parent), value in edges.items():
        if parent >= child:
            raise ValueError("Synthetic edges must follow topological feature order")
        weights[child, parent] = float(value)
    intercept = np.zeros(d, dtype=float) if intercept is None else np.asarray(intercept, dtype=float)
    noise_std = np.full(d, 0.8, dtype=float) if noise_std is None else np.asarray(noise_std, dtype=float)
    lower = np.full(d, -4.5, dtype=float)
    upper = np.full(d, 4.5, dtype=float)
    scm = LinearGaussianSCM(weights, intercept, noise_std, lower, upper)
    constraints = tuple(
        FeatureConstraint(
            names[j], lower[j], upper[j],
            mutable=j not in immutable,
            direction=directions.get(j, "any"),
            step=0.25 if j not in immutable else None,
            cost_weight=0.0 if j in immutable else float(costs[j]),
        )
        for j in range(d)
    )
    context = ActionContext(constraints, budget=float(budget), execution_noise_scale=float(noise_scale))
    return SyntheticDomain(name, names, scm, context, np.asarray(target_weights, dtype=float), float(target_bias), str(target_kind))


def _credit_domain() -> SyntheticDomain:
    return _make_synthetic(
        "credit_scm",
        ("age", "employment", "income", "savings", "debt", "credit_history"),
        {(1,0):0.18,(2,0):0.12,(2,1):0.45,(3,2):0.35,(4,2):-0.30,(4,3):-0.25,(5,1):0.20,(5,4):-0.35},
        np.array([0.05,0.35,0.60,0.50,-0.75,0.65]), -0.20,
        immutable={0}, directions={1:"increase",2:"increase",3:"increase",4:"decrease",5:"increase"},
        costs=np.array([0,1.0,0.8,0.6,1.1,1.4]), budget=1.45, noise_scale=0.10,
        intercept=np.array([0,0,0,0,0.25,0]), noise_std=np.array([0.8,0.7,0.9,0.8,0.8,0.7]),
    )


def _employment_domain() -> SyntheticDomain:
    return _make_synthetic(
        "employment_scm",
        ("age", "education", "skills", "experience", "income", "stability"),
        {(1,0):0.10,(2,1):0.42,(3,0):0.16,(3,2):0.30,(4,1):0.20,(4,2):0.50,(4,3):0.35,(5,3):0.35,(5,4):0.30},
        np.array([0,0.25,0.60,0.40,0.50,0.55]), -0.25,
        immutable={0}, directions={1:"increase",2:"increase",3:"increase",4:"increase",5:"increase"},
        costs=np.array([0,1.4,0.9,0.8,0.7,1.0]), budget=1.35, noise_scale=0.12,
        intercept=np.array([0,0,-0.1,0,0,0]), noise_std=np.array([0.9,0.7,0.8,0.8,0.8,0.7]),
        target_kind="interaction",
    )


def _administrative_domain() -> SyntheticDomain:
    return _make_synthetic(
        "administrative_scm",
        ("age", "tenure", "load", "resources", "arrears", "history"),
        {(1,0):0.22,(2,1):0.25,(3,1):0.20,(3,2):-0.20,(4,2):0.45,(4,3):-0.35,(5,1):0.25,(5,4):-0.30},
        np.array([0,0.05,-0.55,0.65,-0.70,0.35]), -0.10,
        immutable={0,1,5}, directions={2:"decrease",3:"increase",4:"decrease"},
        costs=np.array([0,0,0.8,0.8,1.2,0]), budget=1.15, noise_scale=0.10,
        intercept=np.array([0,0,0.2,0,0,0]), noise_std=np.array([0.9,0.7,0.8,0.8,0.8,0.7]),
        target_kind="threshold",
    )


def _education_domain() -> SyntheticDomain:
    return _make_synthetic(
        "education_scm",
        ("age", "attendance", "study_time", "support", "performance", "engagement"),
        {(1,0):-0.08,(2,1):0.20,(3,0):-0.05,(4,1):0.30,(4,2):0.50,(4,3):0.25,(5,2):0.25,(5,4):0.35},
        np.array([0,0.35,0.55,0.30,0.70,0.45]), -0.30,
        immutable={0}, directions={1:"increase",2:"increase",3:"increase",4:"increase",5:"increase"},
        costs=np.array([0,0.7,1.0,0.8,1.3,0.7]), budget=1.30, noise_scale=0.11,
        target_kind="oscillatory",
    )


def _housing_domain() -> SyntheticDomain:
    return _make_synthetic(
        "housing_scm",
        ("region", "income", "savings", "debt_ratio", "payment_capacity", "stability"),
        {(1,0):0.12,(2,1):0.38,(3,1):-0.25,(3,2):-0.25,(4,1):0.40,(4,3):-0.45,(5,1):0.15,(5,4):0.30},
        np.array([0,0.45,0.35,-0.65,0.70,0.45]), -0.18,
        immutable={0}, directions={1:"increase",2:"increase",3:"decrease",4:"increase",5:"increase"},
        costs=np.array([0,0.9,0.6,1.0,0.8,1.1]), budget=1.35, noise_scale=0.10,
        target_kind="quadratic",
    )


def _mobility_domain() -> SyntheticDomain:
    return _make_synthetic(
        "mobility_scm",
        ("location", "access", "training", "experience", "opportunity", "readiness"),
        {(1,0):0.20,(2,1):0.28,(3,2):0.35,(4,0):0.18,(4,1):0.25,(4,3):0.32,(5,2):0.25,(5,4):0.42},
        np.array([0,0.25,0.45,0.40,0.55,0.65]), -0.22,
        immutable={0}, directions={1:"increase",2:"increase",3:"increase",4:"increase",5:"increase"},
        costs=np.array([0,0.8,0.8,0.9,1.0,0.7]), budget=1.25, noise_scale=0.13,
        target_kind="piecewise",
    )


def _fit_proxy_scm(X: np.ndarray) -> LinearGaussianSCM:
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    weights = np.zeros((d, d), dtype=float)
    intercept = np.zeros(d, dtype=float)
    noise_std = np.zeros(d, dtype=float)
    for j in range(d):
        if j == 0:
            intercept[j] = float(np.mean(X[:, j]))
            residual = X[:, j] - intercept[j]
        else:
            design = np.column_stack([np.ones(X.shape[0]), X[:, :j]])
            beta, *_ = np.linalg.lstsq(design, X[:, j], rcond=None)
            intercept[j] = beta[0]
            weights[j, :j] = beta[1:]
            residual = X[:, j] - design @ beta
        noise_std[j] = max(float(np.std(residual, ddof=1)), 1e-3)
    pad = np.maximum(0.25, 0.05 * np.maximum(np.ptp(X, axis=0), 1e-3))
    lower = np.min(X, axis=0) - pad
    upper = np.max(X, axis=0) + pad
    return LinearGaussianSCM(weights, intercept, noise_std, lower, upper)


def _empirical_context(names: tuple[str, ...], lower: np.ndarray, upper: np.ndarray) -> ActionContext:
    constraints = []
    for j, name in enumerate(names):
        immutable = j == 0
        constraints.append(FeatureConstraint(
            name=name,
            lower=float(lower[j]), upper=float(upper[j]),
            mutable=not immutable,
            direction="any",
            step=None,
            cost_weight=0.0 if immutable else 1.0,
        ))
    return ActionContext(tuple(constraints), budget=1.15, execution_noise_scale=0.08)


def _build_empirical(name: str, X: np.ndarray, y: np.ndarray, names: list[str], *, max_features: int = 8) -> EmpiricalBenchmarkDomain:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    # Feature subset is fixed by column order, not chosen using the full sample.
    # This avoids data-dependent preprocessing before experimental splitting.
    chosen = np.arange(min(max_features, X.shape[1]))
    X = X[:, chosen]
    feature_names = tuple(str(names[j]).replace(" ", "_") for j in chosen)
    # Do not fit bounds, scale, or any structural proxy on the full dataset.
    # These objects are populated only after the experimental split using
    # predictor-train via ``for_reference_data``.
    return EmpiricalBenchmarkDomain(name, feature_names, None, None, X, y, None)


@lru_cache(maxsize=1)
def _empirical_domains() -> tuple[EmpiricalBenchmarkDomain, ...]:
    bc = load_breast_cancer()
    wine = load_wine()
    iris = load_iris()
    diabetes = load_diabetes()
    # Binary tasks are defined without touching the later experimental splits.
    wine_mask = wine.target != 2
    iris_mask = iris.target != 2
    # Fixed, pre-specified threshold for the stress classification task.  Do not
    # derive a target cut point from the full sample before splitting.
    diabetes_y = (diabetes.target >= 140.0).astype(int)
    return (
        _build_empirical("breast_cancer_real", bc.data, bc.target.astype(int), list(bc.feature_names)),
        _build_empirical("wine_real", wine.data[wine_mask], wine.target[wine_mask].astype(int), list(wine.feature_names)),
        _build_empirical("iris_real", iris.data[iris_mask], iris.target[iris_mask].astype(int), list(iris.feature_names), max_features=4),
        _build_empirical("diabetes_binarized_real", diabetes.data, diabetes_y, list(diabetes.feature_names)),
    )


_SYNTHETIC = (_credit_domain(), _employment_domain(), _administrative_domain(), _education_domain(), _housing_domain(), _mobility_domain())


def _domain_map() -> dict[str, Domain]:
    all_domains = list(_SYNTHETIC) + list(_empirical_domains())
    return {domain.name: domain for domain in all_domains}


def get_domain(name: str) -> Domain:
    domains = _domain_map()
    try:
        return domains[name]
    except KeyError as error:
        raise KeyError(f"Unknown domain {name!r}; available={sorted(domains)}") from error


def available_domains() -> tuple[str, ...]:
    return tuple(sorted(_domain_map()))


def primary_inference_domains() -> tuple[str, ...]:
    return tuple(domain.name for domain in _SYNTHETIC)


def primary_domain_protocol() -> dict[str, dict[str, object]]:
    """Canonical, hashable specification of the confirmatory SCM blocks."""
    import hashlib, json
    out: dict[str, dict[str, object]] = {}
    for domain in _SYNTHETIC:
        payload = {
            "name": domain.name,
            "feature_names": list(domain.feature_names),
            "target_kind": domain.target_kind,
            "target_weights": np.asarray(domain.target_weights, float).tolist(),
            "target_bias": float(domain.target_bias),
            "scm_weights": np.asarray(domain.scm.weights, float).tolist(),
            "scm_intercept": np.asarray(domain.scm.intercept, float).tolist(),
            "scm_noise_std": np.asarray(domain.scm.noise_std, float).tolist(),
            "lower": np.asarray(domain.scm.lower, float).tolist(),
            "upper": np.asarray(domain.scm.upper, float).tolist(),
            "constraints": [
                {
                    "name": c.name, "lower": c.lower, "upper": c.upper,
                    "mutable": c.mutable, "direction": c.direction,
                    "step": c.step, "cost_weight": c.cost_weight,
                }
                for c in domain.context.constraints
            ],
            "budget": float(domain.context.budget),
            "execution_noise_scale": float(domain.context.execution_noise_scale),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        out[domain.name] = {
            "target_kind": domain.target_kind,
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "dimension": len(domain.feature_names),
        }
    return out
