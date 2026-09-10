from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .constraints import action_legality, normalized_action_cost
from .models import BinaryModel
from .scm import LinearGaussianSCM
from .types import ActionContext, CandidateRecourse, EvidenceVector


@dataclass
class PlausibilityModel:
    n_neighbors: int = 10
    _nn: NearestNeighbors | None = None
    _distance_scale: float = 1.0
    _center: np.ndarray | None = None
    _feature_scale: np.ndarray | None = None
    _query_neighbors: int = 1

    def fit(self, X: np.ndarray) -> "PlausibilityModel":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("PlausibilityModel requires at least two rows")
        if not np.all(np.isfinite(X)):
            raise ValueError("Plausibility reference data must be finite")
        # Standardize each coordinate using predictor-train statistics so a
        # large-unit feature cannot dominate Euclidean neighborhood geometry.
        self._center = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = q75 - q25
        std = np.std(X, axis=0, ddof=1)
        self._feature_scale = np.where(iqr > 1e-9, iqr, np.where(std > 1e-9, std, 1.0))
        Z = (X - self._center) / self._feature_scale
        # Estimate reference scale with one extra neighbor so the self-neighbor
        # does not reduce the effective neighborhood size. Query scoring then
        # uses exactly min(k, n_reference) neighbors.
        self._query_neighbors = min(max(1, self.n_neighbors), X.shape[0])
        self._nn = NearestNeighbors(n_neighbors=self._query_neighbors).fit(Z)
        scale_neighbors = min(self._query_neighbors + 1, X.shape[0])
        distances, _ = self._nn.kneighbors(Z, n_neighbors=scale_neighbors)
        positive = distances[distances > 1e-12]
        self._distance_scale = float(np.median(positive)) if positive.size else 1.0
        self._distance_scale = max(self._distance_scale, 1e-9)
        return self

    def score(self, x: np.ndarray) -> float:
        if self._nn is None or self._center is None or self._feature_scale is None:
            raise RuntimeError("PlausibilityModel is not fitted")
        x = np.asarray(x, dtype=float)
        if x.shape != self._center.shape or not np.all(np.isfinite(x)):
            raise ValueError("Plausibility query has invalid shape or non-finite values")
        z = (x - self._center) / self._feature_scale
        distances, _ = self._nn.kneighbors(z.reshape(1, -1), n_neighbors=self._query_neighbors)
        distance = float(np.mean(distances))
        return float(np.exp(-distance / self._distance_scale))


def individual_feasibility_score(candidate: CandidateRecourse, context: ActionContext) -> float:
    legal, reasons = action_legality(candidate, context)
    if legal:
        return 1.0
    changed = max(1, int(candidate.action_mask.sum()))
    violations = len(reasons)
    return float(max(0.0, 1.0 - violations / changed))


def causal_consistency_score(candidate: CandidateRecourse, scm: LinearGaussianSCM) -> float:
    intervention = candidate.intervention_dict()
    implied = scm.counterfactual(candidate.original, intervention)
    scale = np.maximum(scm.upper - scm.lower, 1e-9)
    error = np.sqrt(np.mean(((candidate.proposed - implied) / scale) ** 2))
    return float(np.exp(-5.0 * error))


def nominal_effectiveness_score(candidate: CandidateRecourse, model: BinaryModel) -> float:
    probability = model.predict_proba(candidate.proposed.reshape(1, -1))[0, candidate.target_class]
    return float(np.clip(probability, 0.0, 1.0))


def cost_affordability_score(candidate: CandidateRecourse, context: ActionContext) -> float:
    cost = normalized_action_cost(candidate, context)
    if context.budget == 0:
        return float(cost == 0)
    ratio = cost / context.budget
    return float(np.exp(-ratio))


def implementation_robustness_score(
    candidate: CandidateRecourse,
    model: BinaryModel,
    context: ActionContext,
    rng: np.random.Generator,
    *,
    n_samples: int = 64,
    scm: LinearGaussianSCM | None = None,
) -> float:
    """Probability that noisy execution still reaches the target.

    For causal candidates, execution noise is applied to the *direct action* and
    descendants are regenerated through the SCM. This avoids treating downstream
    causal effects as actions. If no SCM is supplied, the function falls back to
    direct-state perturbation for generic external candidates.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    changed = np.flatnonzero(candidate.action_mask)
    if changed.size == 0:
        return nominal_effectiveness_score(candidate, model)
    if scm is not None:
        intervention=candidate.intervention_dict()
        noise=np.zeros((n_samples, candidate.original.size),dtype=float)
        for index in changed:
            constraint=context.constraints[int(index)]
            scale=context.execution_noise_scale*(constraint.upper-constraint.lower)
            noise[:, int(index)]=rng.normal(0.0,scale,size=n_samples)
        samples=scm.counterfactual_batch(
            candidate.original, intervention, execution_noise=noise,
            runtime=getattr(model, "runtime", None),
        )
        valid=scm.is_valid_batch(samples)
        success=np.zeros(n_samples,dtype=bool)
        if np.any(valid):
            success[valid]=model.predict(samples[valid]) == candidate.target_class
        # Invalid post-intervention states are execution failures, matching the
        # deployment semantics without importing oracle labels.
        return float(np.mean(success))
    else:
        samples = np.repeat(candidate.proposed.reshape(1, -1), n_samples, axis=0)
        for index in changed:
            constraint = context.constraints[int(index)]
            scale = context.execution_noise_scale * (constraint.upper - constraint.lower)
            samples[:, index] += rng.normal(0.0, scale, size=n_samples)
    predictions = model.predict(samples)
    return float(np.mean(predictions == candidate.target_class))


def build_evidence(
    candidate: CandidateRecourse,
    *,
    model: BinaryModel,
    context: ActionContext,
    scm: LinearGaussianSCM,
    plausibility: PlausibilityModel,
    rng: np.random.Generator,
    robustness_samples: int = 64,
) -> EvidenceVector:
    return EvidenceVector(
        individual_feasibility=individual_feasibility_score(candidate, context),
        causal_consistency=causal_consistency_score(candidate, scm),
        plausibility=plausibility.score(candidate.proposed),
        nominal_effectiveness=nominal_effectiveness_score(candidate, model),
        cost_affordability=cost_affordability_score(candidate, context),
        implementation_robustness=implementation_robustness_score(
            candidate, model, context, rng, n_samples=robustness_samples, scm=scm
        ),
    )
