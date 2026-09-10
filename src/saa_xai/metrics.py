from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class SelectiveMetrics:
    non_actionable_recommendation_rate: float
    actionability_coverage: float
    useful_recourse_coverage: float
    abstention_rate: float
    released: int
    total: int
    failures_released: int


def selective_metrics(actionable: np.ndarray, release: np.ndarray) -> SelectiveMetrics:
    actionable = np.asarray(actionable, dtype=bool)
    release = np.asarray(release, dtype=bool)
    if actionable.shape != release.shape:
        raise ValueError("actionable and release must have equal shape")
    total = int(actionable.size)
    released = int(release.sum())
    failures = int((release & ~actionable).sum())
    useful = int((release & actionable).sum())
    # At zero release the conditional risk P(failure | release) is undefined.
    risk = float(failures / released) if released else float("nan")
    coverage = float(released / total) if total else float("nan")
    useful_coverage = float(useful / total) if total else float("nan")
    return SelectiveMetrics(
        non_actionable_recommendation_rate=risk,
        actionability_coverage=coverage,
        useful_recourse_coverage=useful_coverage,
        abstention_rate=(1.0 - coverage) if math.isfinite(coverage) else float("nan"),
        released=released,
        total=total,
        failures_released=failures,
    )


def actionability_failure_reduction(actionable: np.ndarray, release: np.ndarray) -> float:
    actionable = np.asarray(actionable, dtype=bool)
    if actionable.size == 0:
        return float("nan")
    baseline_risk = float(np.mean(~actionable))
    gated = selective_metrics(actionable, release)
    if gated.released == 0:
        return float("nan")
    if baseline_risk == 0.0:
        return 0.0 if gated.non_actionable_recommendation_rate == 0.0 else float("nan")
    return float(1.0 - gated.non_actionable_recommendation_rate / baseline_risk)


def risk_coverage_curve(scores: np.ndarray, actionable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical selective risk--coverage curve for a lower-is-safer score.

    Only *attainable* threshold operating points are returned. Samples tied at
    the same score are released together; the curve therefore never invents an
    ordering inside a tie that a deterministic threshold gate cannot realize.
    The leading (0, 0) point is a plotting convention; conditional risk at zero
    releases is still undefined in :func:`selective_metrics`.
    """
    scores = np.asarray(scores, dtype=float)
    actionable = np.asarray(actionable, dtype=bool)
    if scores.shape != actionable.shape or scores.ndim != 1:
        raise ValueError("scores and actionable must be equal vectors")
    if np.any(~np.isfinite(scores)):
        raise ValueError("scores must be finite")
    if scores.size == 0:
        return np.array([0.0]), np.array([0.0])

    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    failure = (~actionable[order]).astype(float)
    cumulative_failure = np.cumsum(failure)

    # A threshold can stop only after the last member of a tied-score group.
    group_end = np.r_[s[1:] != s[:-1], True]
    idx = np.flatnonzero(group_end)
    released = idx.astype(float) + 1.0
    coverage = released / float(scores.size)
    risk = cumulative_failure[idx] / released
    return np.concatenate([[0.0], coverage]), np.concatenate([[0.0], risk])


def actionability_aurc(scores: np.ndarray, actionable: np.ndarray) -> float:
    """Area under the empirical selective risk--coverage step curve.

    Risk at each attainable threshold applies to the coverage mass gained at
    that threshold (right-endpoint/Riemann convention). This gives the required
    closed-form extrema: AURC=0 when every candidate is actionable and AURC=1
    when every candidate is non-actionable.
    """
    coverage, risk = risk_coverage_curve(scores, actionable)
    if coverage.size <= 1:
        return 0.0
    delta = np.diff(coverage)
    return float(np.sum(delta * risk[1:]))


def coverage_at_risk_bound(scores: np.ndarray, actionable: np.ndarray, alpha: float) -> float:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0,1]")
    coverage, risk = risk_coverage_curve(scores, actionable)
    eligible = coverage[risk <= alpha]
    return float(np.max(eligible)) if eligible.size else 0.0
