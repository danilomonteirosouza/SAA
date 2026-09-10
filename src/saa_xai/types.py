from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass(frozen=True)
class FeatureConstraint:
    name: str
    lower: float
    upper: float
    mutable: bool = True
    direction: str = "any"
    step: float | None = None
    cost_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.lower >= self.upper:
            raise ValueError(f"Invalid bounds for {self.name}")
        if self.direction not in {"any", "increase", "decrease"}:
            raise ValueError(f"Invalid direction for {self.name}")
        if self.step is not None and self.step <= 0:
            raise ValueError("step must be positive")
        if self.cost_weight < 0:
            raise ValueError("cost_weight must be nonnegative")


@dataclass(frozen=True)
class ActionContext:
    constraints: tuple[FeatureConstraint, ...]
    budget: float
    execution_noise_scale: float = 0.05

    def __post_init__(self) -> None:
        if self.budget < 0:
            raise ValueError("budget must be nonnegative")
        if self.execution_noise_scale < 0:
            raise ValueError("execution_noise_scale must be nonnegative")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.constraints)


@dataclass
class CandidateRecourse:
    original: np.ndarray
    proposed: np.ndarray
    target_class: int
    generator: str
    instance_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    # Direct user interventions are distinct from downstream state changes.
    # If omitted, every changed coordinate is interpreted as a direct action,
    # which preserves the semantics of non-causal recourse generators.
    intervention: dict[int, float] | None = None

    def __post_init__(self) -> None:
        self.original = np.asarray(self.original, dtype=float).copy()
        self.proposed = np.asarray(self.proposed, dtype=float).copy()
        if self.original.ndim != 1 or self.proposed.ndim != 1:
            raise ValueError("CandidateRecourse vectors must be one-dimensional")
        if self.original.shape != self.proposed.shape:
            raise ValueError("original and proposed must have equal shape")
        if self.target_class not in {0, 1}:
            raise ValueError("target_class must be 0 or 1")
        if not np.all(np.isfinite(self.original)) or not np.all(np.isfinite(self.proposed)):
            raise ValueError("CandidateRecourse vectors must be finite")
        if self.intervention is None:
            self.intervention = {
                int(index): float(self.proposed[index])
                for index in np.flatnonzero(~np.isclose(self.proposed - self.original, 0.0, atol=1e-12))
            }
        else:
            normalized: dict[int, float] = {}
            for raw_index, raw_value in dict(self.intervention).items():
                index = int(raw_index); value = float(raw_value)
                if index < 0 or index >= self.original.size:
                    raise ValueError(f"Intervention index out of range: {index}")
                if not np.isfinite(value):
                    raise ValueError("Intervention values must be finite")
                normalized[index] = value
            self.intervention = normalized

    @property
    def delta(self) -> np.ndarray:
        """State change between factual and proposed counterfactual outcome."""
        return self.proposed - self.original

    @property
    def changed_mask(self) -> np.ndarray:
        """Coordinates changed in the final state, including causal descendants."""
        return ~np.isclose(self.delta, 0.0, atol=1e-12)

    @property
    def action_mask(self) -> np.ndarray:
        """Coordinates on which the subject is asked to intervene directly."""
        mask = np.zeros(self.original.size, dtype=bool)
        if self.intervention:
            mask[list(self.intervention)] = True
        return mask

    @property
    def action_delta(self) -> np.ndarray:
        """Direct intervention change, excluding downstream causal effects."""
        delta = np.zeros(self.original.size, dtype=float)
        for index, value in (self.intervention or {}).items():
            delta[int(index)] = float(value) - float(self.original[int(index)])
        return delta

    def intervention_dict(self) -> dict[int, float]:
        return {int(index): float(value) for index, value in (self.intervention or {}).items()}


@dataclass(frozen=True)
class OracleOutcome:
    actionable: bool
    success_probability: float
    legal: bool
    within_budget: bool
    valid_fraction: float
    mean_cost: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceVector:
    individual_feasibility: float
    causal_consistency: float
    plausibility: float
    nominal_effectiveness: float
    cost_affordability: float
    implementation_robustness: float

    def as_array(self) -> np.ndarray:
        return np.asarray([
            self.individual_feasibility,
            self.causal_consistency,
            self.plausibility,
            self.nominal_effectiveness,
            self.cost_affordability,
            self.implementation_robustness,
        ], dtype=float)

    @staticmethod
    def names() -> tuple[str, ...]:
        return (
            "individual_feasibility",
            "causal_consistency",
            "plausibility",
            "nominal_effectiveness",
            "cost_affordability",
            "implementation_robustness",
        )
