from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class ThresholdCertificate:
    threshold: float
    accepted: int
    total: int
    failures: int
    empirical_risk: float
    upper_risk_bound: float
    coverage: float
    certified: bool


@dataclass(frozen=True)
class GateCertificate:
    alpha: float
    delta: float
    threshold: float | None
    coverage: float
    upper_risk_bound: float
    accepted: int
    candidates_tested: int
    certificates: tuple[ThresholdCertificate, ...]

    @property
    def has_release_region(self) -> bool:
        return self.threshold is not None


def clopper_pearson_upper(failures: int, n: int, delta: float) -> float:
    """One-sided exact binomial upper confidence bound.

    Returns U such that the coverage of [0,U] is at least 1-delta for a fixed
    Bernoulli sampling problem under the usual iid assumption.
    """
    failures = int(failures)
    n = int(n)
    if n < 0 or failures < 0 or failures > n:
        raise ValueError("Require 0 <= failures <= n")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")
    if n == 0:
        return 1.0
    if failures == n:
        return 1.0
    return float(beta.ppf(1.0 - delta, failures + 1, n - failures))


def fixed_threshold_grid(scores: np.ndarray, *, points: int = 31) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores must be a non-empty vector")
    if points < 2:
        raise ValueError("points must be >=2")
    if np.any(~np.isfinite(scores)):
        raise ValueError("scores must be finite")
    quantiles = np.linspace(0.0, 1.0, points)
    # The gate convention is lower-is-safer, but baseline score ranges need not
    # be [0,1] (e.g. distance/cost controls).  The largest finite float is a
    # universal, a-priori release-all boundary for validated finite scores.  It
    # avoids non-standard Infinity values in JSON/CSV artifacts while remaining
    # independent of gate-cal labels and inside the simultaneous test family.
    release_all = np.finfo(float).max
    grid = np.unique(np.concatenate((np.quantile(scores, quantiles), [release_all])))
    return np.asarray(grid, dtype=float)


def certify_thresholds(
    scores: np.ndarray,
    failure: np.ndarray,
    thresholds: np.ndarray,
    *,
    alpha: float,
    delta: float,
    min_accept: int = 1,
) -> GateCertificate:
    """Certify a selective-release threshold with simultaneous exact bounds.

    Thresholds must be fixed before observing this gate-calibration sample.
    A Bonferroni allocation delta/m yields simultaneous confidence at least
    1-delta over m threshold candidates. The selected certified threshold can
    therefore be chosen after evaluating the gate-calibration sample without
    invalidating the familywise confidence statement.
    """
    scores = np.asarray(scores, dtype=float)
    failure = np.asarray(failure, dtype=int)
    thresholds = np.unique(np.asarray(thresholds, dtype=float))
    if scores.ndim != 1 or failure.shape != scores.shape:
        raise ValueError("scores and failure must be equal one-dimensional arrays")
    if thresholds.ndim != 1 or thresholds.size == 0:
        raise ValueError("At least one fixed threshold is required")
    if np.any(~np.isfinite(scores)) or np.any(~np.isfinite(thresholds)):
        raise ValueError("scores and thresholds must be finite")
    if any(value not in {0, 1} for value in np.unique(failure)):
        raise ValueError("failure must be binary")
    if not 0.0 < alpha < 1.0 or not 0.0 < delta < 1.0:
        raise ValueError("alpha and delta must lie in (0,1)")
    if min_accept < 1:
        raise ValueError("min_accept must be positive")
    per_test_delta = delta / thresholds.size
    rows: list[ThresholdCertificate] = []
    for threshold in thresholds:
        release = scores <= threshold
        n = int(release.sum())
        k = int(failure[release].sum()) if n else 0
        empirical = float(k / n) if n else float("nan")
        upper = clopper_pearson_upper(k, n, per_test_delta) if n else 1.0
        coverage = float(n / scores.size) if scores.size else 0.0
        certified = n >= min_accept and upper <= alpha
        rows.append(ThresholdCertificate(
            threshold=float(threshold),
            accepted=n,
            total=int(scores.size),
            failures=k,
            empirical_risk=empirical,
            upper_risk_bound=upper,
            coverage=coverage,
            certified=bool(certified),
        ))
    feasible = [row for row in rows if row.certified]
    if not feasible:
        return GateCertificate(alpha, delta, None, 0.0, 1.0, 0, int(scores.size), tuple(rows))
    best = max(feasible, key=lambda row: (row.coverage, row.threshold))
    return GateCertificate(alpha, delta, best.threshold, best.coverage, best.upper_risk_bound, best.accepted, int(scores.size), tuple(rows))


def release_mask(scores: np.ndarray, certificate: GateCertificate) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if certificate.threshold is None:
        return np.zeros(scores.shape, dtype=bool)
    return scores <= certificate.threshold
