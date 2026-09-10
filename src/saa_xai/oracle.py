from __future__ import annotations

import numpy as np
from .constraints import action_legality, normalized_action_cost
from .types import ActionContext, CandidateRecourse, OracleOutcome
from .scm import LinearGaussianSCM
from .models import BinaryModel


class SCMActionabilityOracle:
    """Independent interventional ground-truth oracle.

    The oracle derives outcomes from the known data-generating SCM and the
    predictive model. Evidence features are not used to construct labels.
    """

    def __init__(
        self,
        scm: LinearGaussianSCM,
        model: BinaryModel,
        context: ActionContext,
        *,
        n_samples: int = 256,
        success_threshold: float = 0.80,
        min_valid_fraction: float = 0.95,
    ) -> None:
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        if not 0.0 < success_threshold <= 1.0:
            raise ValueError("success_threshold must lie in (0,1]")
        if not 0.0 < min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must lie in (0,1]")
        self.scm = scm
        self.model = model
        self.context = context
        self.n_samples = int(n_samples)
        self.success_threshold = float(success_threshold)
        self.min_valid_fraction = float(min_valid_fraction)

    def evaluate(self, candidate: CandidateRecourse, rng: np.random.Generator) -> OracleOutcome:
        legal, legal_reasons = action_legality(candidate, self.context)
        cost = normalized_action_cost(candidate, self.context)
        within_budget = cost <= self.context.budget + 1e-12
        intervention = candidate.intervention_dict()
        execution_noise = np.zeros((self.n_samples, candidate.original.size), dtype=float)
        for index in intervention:
            scale = self.context.execution_noise_scale * (self.context.constraints[index].upper - self.context.constraints[index].lower)
            execution_noise[:, index] = rng.normal(0.0, scale, size=self.n_samples)
        telemetry: dict[str, object] = {}
        posts = self.scm.counterfactual_batch(
            candidate.original, intervention, execution_noise=execution_noise,
            runtime=getattr(self.model, "runtime", None), telemetry=telemetry,
        )
        valid_mask = self.scm.is_valid_batch(posts)
        valid = int(valid_mask.sum())
        successes = 0
        if valid:
            # One provider call lets a CUDA-capable predictive model batch the
            # computationally dominant target evaluation without changing the oracle.
            predictions = self.model.predict(posts[valid_mask])
            successes = int(np.sum(predictions == candidate.target_class))
        success_probability = successes / self.n_samples
        valid_fraction = valid / self.n_samples
        reasons = list(legal_reasons)
        if not within_budget:
            reasons.append("budget_exceeded")
        if valid_fraction < self.min_valid_fraction:
            reasons.append("invalid_post_intervention_state")
        if success_probability < self.success_threshold:
            reasons.append("insufficient_interventional_success")
        actionable = legal and within_budget and valid_fraction >= self.min_valid_fraction and success_probability >= self.success_threshold
        return OracleOutcome(
            actionable=bool(actionable),
            success_probability=float(success_probability),
            legal=bool(legal),
            within_budget=bool(within_budget),
            valid_fraction=float(valid_fraction),
            mean_cost=float(cost),
            reasons=tuple(reasons),
        )
