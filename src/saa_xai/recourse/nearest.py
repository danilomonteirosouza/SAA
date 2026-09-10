from __future__ import annotations

import numpy as np
from .base import RecourseGenerator
from ..constraints import project_to_constraints
from ..models import BinaryModel
from ..types import ActionContext, CandidateRecourse


class NearestPositiveRecourse(RecourseGenerator):
    name = "nearest_positive"

    def __init__(self):
        self._positive: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    def fit(self, X, y, model, context):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        positive = X[y == 1]
        if positive.shape[0] == 0:
            positive = X[model.predict(X) == 1]
        if positive.shape[0] == 0:
            raise ValueError("NearestPositiveRecourse requires positive reference points")
        self._positive = positive.copy()
        scale = np.ptp(X, axis=0)
        self._scale = np.where(scale > 1e-9, scale, 1.0)
        return self

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        if self._positive is None or self._scale is None:
            raise RuntimeError("Generator must be fitted")
        x = np.asarray(x, dtype=float)
        distances = np.sqrt(np.sum(((self._positive - x) / self._scale) ** 2, axis=1))
        order = np.argsort(distances)
        best = None
        best_prob = -1.0
        for ref_index in order[: min(128, order.size)]:
            reference = self._positive[int(ref_index)]
            proposal = x.copy()
            for index, constraint in enumerate(context.constraints):
                if constraint.mutable:
                    proposal[index] = reference[index]
            proposal = project_to_constraints(x, proposal, context)
            probability = float(model.predict_proba(proposal.reshape(1, -1))[0, target_class])
            if probability > best_prob:
                best = proposal
                best_prob = probability
            if probability >= 0.5:
                break
        assert best is not None
        return CandidateRecourse(x, best, target_class, self.name, instance_id, {"target_probability": best_prob})
