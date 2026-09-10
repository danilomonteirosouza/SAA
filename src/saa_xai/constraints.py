from __future__ import annotations

import numpy as np
from .types import ActionContext, CandidateRecourse


def normalized_action_cost(candidate: CandidateRecourse, context: ActionContext) -> float:
    if len(context.constraints) != candidate.original.size:
        raise ValueError("Constraint count does not match feature dimension")
    total = 0.0
    for index, constraint in enumerate(context.constraints):
        scale = constraint.upper - constraint.lower
        change = abs(float(candidate.action_delta[index])) / scale
        total += constraint.cost_weight * change
    return float(total)


def action_legality(candidate: CandidateRecourse, context: ActionContext, *, atol: float = 1e-9) -> tuple[bool, tuple[str, ...]]:
    if len(context.constraints) != candidate.original.size:
        raise ValueError("Constraint count does not match feature dimension")
    reasons: list[str] = []
    for index, constraint in enumerate(context.constraints):
        before = float(candidate.original[index])
        after = float(candidate.proposed[index])
        delta = float(candidate.action_delta[index])
        directly_acted = bool(candidate.action_mask[index])
        action_value = float(candidate.intervention[index]) if directly_acted else before
        if directly_acted and (action_value < constraint.lower - atol or action_value > constraint.upper + atol):
            reasons.append(f"{constraint.name}:out_of_bounds")
        if not constraint.mutable and directly_acted and abs(delta) > atol:
            reasons.append(f"{constraint.name}:immutable")
        if directly_acted and constraint.direction == "increase" and delta < -atol:
            reasons.append(f"{constraint.name}:wrong_direction")
        if directly_acted and constraint.direction == "decrease" and delta > atol:
            reasons.append(f"{constraint.name}:wrong_direction")
        if directly_acted and constraint.step is not None and abs(delta) > atol:
            steps = delta / constraint.step
            if not np.isclose(steps, round(steps), atol=1e-7):
                reasons.append(f"{constraint.name}:invalid_step")
    return (not reasons), tuple(reasons)


def project_to_constraints(original: np.ndarray, proposal: np.ndarray, context: ActionContext) -> np.ndarray:
    original = np.asarray(original, dtype=float)
    proposal = np.asarray(proposal, dtype=float).copy()
    if original.shape != proposal.shape or original.size != len(context.constraints):
        raise ValueError("Dimension mismatch")
    for index, constraint in enumerate(context.constraints):
        value = float(proposal[index])
        if not constraint.mutable:
            value = float(original[index])
        if constraint.direction == "increase":
            value = max(value, float(original[index]))
        elif constraint.direction == "decrease":
            value = min(value, float(original[index]))
        value = min(max(value, constraint.lower), constraint.upper)
        if constraint.step is not None:
            delta = value - float(original[index])
            value = float(original[index]) + round(delta / constraint.step) * constraint.step
            value = min(max(value, constraint.lower), constraint.upper)
        proposal[index] = value
    return proposal
