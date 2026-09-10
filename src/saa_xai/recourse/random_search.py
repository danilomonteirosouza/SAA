from __future__ import annotations

import numpy as np
from .base import RecourseGenerator
from ..constraints import normalized_action_cost, project_to_constraints
from ..models import BinaryModel
from ..types import ActionContext, CandidateRecourse


class RandomSearchRecourse(RecourseGenerator):
    name = "random_search"

    def __init__(self, n_candidates: int = 192, mutation_scale: float = 0.35):
        if n_candidates < 1:
            raise ValueError("n_candidates must be positive")
        if mutation_scale <= 0:
            raise ValueError("mutation_scale must be positive")
        self.n_candidates = int(n_candidates)
        self.mutation_scale = float(mutation_scale)

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        x = np.asarray(x, dtype=float)
        proposals = []
        for _ in range(self.n_candidates):
            proposal = x.copy()
            for index, constraint in enumerate(context.constraints):
                if not constraint.mutable:
                    continue
                span = constraint.upper - constraint.lower
                raw = rng.normal(0.0, self.mutation_scale * span)
                if constraint.direction == "increase":
                    raw = abs(raw)
                elif constraint.direction == "decrease":
                    raw = -abs(raw)
                proposal[index] += raw
            proposal = project_to_constraints(x, proposal, context)
            prob = float(model.predict_proba(proposal.reshape(1, -1))[0, target_class])
            candidate = CandidateRecourse(x, proposal, target_class, self.name, instance_id, {"target_probability": prob})
            cost = normalized_action_cost(candidate, context)
            proposals.append((int(prob >= 0.5), prob, -cost, candidate))
        proposals.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
        return proposals[0][3]
