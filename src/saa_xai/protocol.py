from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any


@dataclass(frozen=True)
class ProtocolCostEstimate:
    domain_blocks: int
    generator_blocks: int
    base_candidate_recourses: int
    shift_candidate_recourses: int
    total_candidate_recourses: int
    oracle_counterfactual_evaluations: int
    robustness_counterfactual_evaluations: int
    approximate_generator_objective_evaluations: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def estimate_protocol_cost(exp: dict[str, Any]) -> ProtocolCostEstimate:
    domains = len(exp.get("domains", []))
    models = len(exp.get("models", []))
    seeds = len(exp.get("seeds", []))
    generators = list(exp.get("generators", []))
    g = len(generators)
    max_instances = exp.get("max_recourse_instances_per_split")
    if max_instances is None:
        raise ValueError("A bounded max_recourse_instances_per_split is required for cost estimation")
    m = int(max_instances)
    caps = {str(k): int(v) for k, v in dict(exp.get("split_instance_caps", {}) or {}).items()}
    per_split = [caps.get(name, m) for name in ("assurance_train", "risk_cal", "gate_cal", "test")]
    # Recourse candidates are built on assurance_train, risk_cal, gate_cal and test.
    base = domains * models * seeds * g * sum(per_split)
    # Shift candidate bundles are generated once per magnitude and then reused for all alpha values.
    shifts = len(exp.get("shift_magnitudes", []))
    shift = domains * models * seeds * g * m * shifts
    total = base + shift
    oracle_samples = int(exp.get("oracle_samples", 1))
    robustness_samples = int(exp.get("robustness_samples", 1))
    shift_oracle = int(exp.get("shift_oracle_samples", oracle_samples))
    shift_robust = int(exp.get("shift_robustness_samples", robustness_samples))
    oracle = base * oracle_samples + shift * shift_oracle
    robust = base * robustness_samples + shift * shift_robust

    settings = dict(exp.get("generator_settings", {}))
    per_candidate = 0
    for name in generators:
        if name == "random_search":
            per_candidate += int(settings.get("random_candidates", 1))
        elif name == "coordinate":
            per_candidate += int(settings.get("coordinate_steps", 1))
        elif name == "care_reference":
            per_candidate += int(settings.get("care_population", 1)) * int(settings.get("care_generations", 1))
        elif name == "individualized_causal_oracle":
            per_candidate += int(settings.get("causal_oracle_candidates", 1))
        elif name == "causal_moea_reference":
            per_candidate += int(settings.get("moea_population", 1)) * int(settings.get("moea_generations", 1))
        elif name == "icarma_objective_reproduction_2026":
            per_candidate += int(settings.get("icarma_candidates", 1))
        else:
            # Nearest/FACE/external amortized generators are conservatively assigned one objective query.
            per_candidate += 1
    # Each generator contributes only to its own candidates, hence mean over g.
    approx_generator = (total // max(g, 1)) * per_candidate
    return ProtocolCostEstimate(
        domain_blocks=domains * models * seeds,
        generator_blocks=domains * models * seeds * g,
        base_candidate_recourses=base,
        shift_candidate_recourses=shift,
        total_candidate_recourses=total,
        oracle_counterfactual_evaluations=oracle,
        robustness_counterfactual_evaluations=robust,
        approximate_generator_objective_evaluations=approx_generator,
    )


def minimum_zero_failure_upper_bound(*, gate_cal_n: int, delta: float, threshold_grid_points: int) -> float:
    """Best-case simultaneous CP bound under the configured gate-cal cap.

    ``fixed_threshold_grid`` adds one release-all boundary to the requested
    quantile points, so ``m <= threshold_grid_points + 1``.  Using that maximum
    family size is conservative for source-protocol feasibility.
    """
    n=int(gate_cal_n); points=int(threshold_grid_points)
    if n < 1 or points < 2 or not 0.0 < float(delta) < 1.0:
        raise ValueError("Invalid risk-control feasibility inputs")
    m=points+1
    per=float(delta)/m
    return float(1.0 - per ** (1.0/n))


def validate_protocol_budget(exp: dict[str, Any]) -> ProtocolCostEstimate:
    estimate = estimate_protocol_cost(exp)
    budget = dict(exp.get("compute_budget", {}))
    required = {
        "max_candidate_recourses": estimate.total_candidate_recourses,
        "max_oracle_counterfactual_evaluations": estimate.oracle_counterfactual_evaluations,
        "max_robustness_counterfactual_evaluations": estimate.robustness_counterfactual_evaluations,
        "max_generator_objective_evaluations": estimate.approximate_generator_objective_evaluations,
    }
    if not budget:
        raise ValueError("FULL publication protocol requires an explicit compute_budget")
    violations = []
    for key, actual in required.items():
        if key not in budget:
            violations.append(f"missing {key}")
            continue
        limit = int(budget[key])
        if limit < 1:
            violations.append(f"{key} must be positive")
        elif actual > limit:
            violations.append(f"{key}: estimated {actual:,} > limit {limit:,}")
    if violations:
        raise ValueError("Protocol compute budget exceeded: " + "; ".join(violations))
    # Reject risk budgets that cannot possibly certify any nonempty release set
    # under the configured gate-cal cap even in the best case of zero failures.
    best = minimum_zero_failure_upper_bound(
        gate_cal_n=int(exp.get("max_recourse_instances_per_split")),
        delta=float(exp.get("confidence_delta", 0.05)),
        threshold_grid_points=int(exp.get("threshold_grid_points", 5)),
    )
    impossible=[float(a) for a in exp.get("risk_budgets", []) if float(a) + 1e-15 < best]
    if impossible:
        raise ValueError(
            "Risk-control resolution is insufficient for configured alphas: "
            f"best-case zero-failure upper bound={best:.6g}, impossible={impossible}"
        )
    return estimate
