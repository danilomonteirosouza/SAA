from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .risk_control import GateCertificate, release_mask


@dataclass(frozen=True)
class GateDecision:
    release: bool
    state: str
    risk_score: float


def binary_gate(scores: np.ndarray, certificate: GateCertificate) -> np.ndarray:
    return release_mask(scores, certificate)


def ternary_gate(scores: np.ndarray, release_threshold: float, abstain_threshold: float) -> list[GateDecision]:
    if release_threshold > abstain_threshold:
        raise ValueError("release_threshold must be <= abstain_threshold")
    decisions: list[GateDecision] = []
    for score in np.asarray(scores, dtype=float):
        if score <= release_threshold:
            state = "release"
            release = True
        elif score <= abstain_threshold:
            state = "explain_only"
            release = False
        else:
            state = "abstain"
            release = False
        decisions.append(GateDecision(release, state, float(score)))
    return decisions
