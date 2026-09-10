from __future__ import annotations

import numpy as np
from .base import RecourseGenerator
from ..constraints import project_to_constraints
from ..types import CandidateRecourse


class CoordinateRecourse(RecourseGenerator):
    name = "coordinate"

    def __init__(self, max_steps: int = 40):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = int(max_steps)

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        x = np.asarray(x, dtype=float)
        current = x.copy()
        current_prob = float(model.predict_proba(current.reshape(1, -1))[0, target_class])
        for _ in range(self.max_steps):
            if current_prob >= 0.5:
                break
            best_proposal = current.copy()
            best_prob = current_prob
            for index, constraint in enumerate(context.constraints):
                if not constraint.mutable:
                    continue
                step = constraint.step or 0.05 * (constraint.upper - constraint.lower)
                directions = [1.0, -1.0]
                if constraint.direction == "increase":
                    directions = [1.0]
                elif constraint.direction == "decrease":
                    directions = [-1.0]
                for direction in directions:
                    proposal = current.copy()
                    proposal[index] += direction * step
                    proposal = project_to_constraints(x, proposal, context)
                    probability = float(model.predict_proba(proposal.reshape(1, -1))[0, target_class])
                    if probability > best_prob + 1e-12:
                        best_prob = probability
                        best_proposal = proposal
            if best_prob <= current_prob + 1e-12:
                break
            current = best_proposal
            current_prob = best_prob
        return CandidateRecourse(x, current, target_class, self.name, instance_id, {"target_probability": current_prob})
