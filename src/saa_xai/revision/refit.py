"""Offline, label-driven reconstruction of the SAA pipeline from persisted artifacts.

The persisted evidence and oracle labels of every split are sufficient to refit
the failure-risk model (assurance-train), the Platt calibrator (risk-cal), the
generator-specific threshold family (risk-cal scores) and the gate-cal
certificate exactly as :mod:`saa_xai.pipeline` does.  Fidelity against the
archived ``risk_predictions.csv`` / ``ablation_results.csv`` is verified by
:func:`fidelity_report` before any offline analysis is trusted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..calibration import make_calibrator
from ..metrics import actionability_aurc, selective_metrics
from ..risk import ActionabilityRiskModel
from ..risk_control import certify_thresholds, fixed_threshold_grid, release_mask
from ..rng import derived_seed
from ..risk_control import clopper_pearson_upper as _cp0
from functools import lru_cache


@lru_cache(maxsize=None)
def _cp_cached(k: int, n: int, per_delta: float) -> float:
    return _cp0(k, n, per_delta) if n else 1.0
from .data import EVIDENCE

FIT_SPLITS = ("assurance_train", "risk_cal")


def pooled(block: pd.DataFrame, split: str) -> pd.DataFrame:
    # The pipeline pools generators in sorted-name order (pipeline._pool).
    part = block[block["split"] == split]
    return part.sort_values("generator", kind="mergesort")


def fit_scores(block: pd.DataFrame, *, features: list[str] | None = None, label: str = "actionable",
               calibrator: str = "platt", seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fit risk model + calibrator on a block; return (raw, calibrated) failure scores for every row of ``block``."""
    features = list(features or EVIDENCE)
    train = pooled(block, "assurance_train")
    rc = pooled(block, "risk_cal")
    if min(len(train), len(rc)) == 0:
        raise RuntimeError("Block lacks assurance_train or risk_cal candidates")
    y_train = train[label].to_numpy(bool)
    y_rc = rc[label].to_numpy(bool)
    model = ActionabilityRiskModel(seed=seed).fit(train[features].to_numpy(float), y_train)
    raw_rc = model.predict_failure_probability(rc[features].to_numpy(float))
    cal = make_calibrator(calibrator, seed=seed).fit(raw_rc, (~y_rc).astype(int))
    raw = model.predict_failure_probability(block[features].to_numpy(float))
    return raw, cal.transform(raw)


@dataclass(frozen=True)
class FamilyResult:
    coverage: float
    useful_coverage: float
    narr: float
    released: int
    failures_released: int
    n_test: int
    threshold: float
    upper: float
    accepted: int
    gate_cal_n: int
    family_size: int
    certified: bool


def certify_family(rc: np.ndarray, gc: np.ndarray, gc_failure: np.ndarray, test: np.ndarray, test_actionable: np.ndarray,
                   *, alpha: float, delta: float = 0.05, min_accept: int = 20, points: int = 5,
                   certifier: Callable | None = None) -> FamilyResult:
    rc = np.asarray(rc, float)
    thresholds = fixed_threshold_grid(rc, points=min(int(points), max(2, rc.size)))
    fn = certifier or certify_thresholds
    cert = fn(np.asarray(gc, float), np.asarray(gc_failure, int), thresholds, alpha=alpha, delta=delta, min_accept=min_accept)
    rel = release_mask(np.asarray(test, float), cert)
    m = selective_metrics(np.asarray(test_actionable, bool), rel)
    return FamilyResult(m.actionability_coverage, m.useful_recourse_coverage, m.non_actionable_recommendation_rate,
                        m.released, m.failures_released, m.total,
                        float(cert.threshold) if cert.threshold is not None else float("nan"),
                        float(cert.upper_risk_bound), int(cert.accepted), int(cert.candidates_tested),
                        len(cert.certificates), cert.threshold is not None)


def iter_families(block: pd.DataFrame, score_col: str, label: str = "actionable"):
    """Yield (generator, rc_scores, gc_scores, gc_failure, test_scores, test_actionable) in persisted order."""
    for generator, g in block.groupby("generator", sort=False):
        rc = g[g["split"] == "risk_cal"]
        gc = g[g["split"] == "gate_cal"]
        te = g[g["split"] == "test"]
        if len(rc) == 0:
            continue
        yield (generator, rc[score_col].to_numpy(float), gc[score_col].to_numpy(float),
               (~gc[label].to_numpy(bool)).astype(int), te[score_col].to_numpy(float), te[label].to_numpy(bool))


def refit_all_blocks(candidates: pd.DataFrame, *, features: list[str] | None = None, label: str = "actionable",
                     out_col: str = "saa_offline", raw_col: str | None = "saa_offline_raw") -> pd.DataFrame:
    """Add offline SAA scores to every candidate row (one fit per dataset x model x seed)."""
    frame = candidates
    cal_out = np.full(len(frame), np.nan)
    raw_out = np.full(len(frame), np.nan)
    positions = np.arange(len(frame))
    for (dataset, model, seed), idx in frame.groupby(["dataset", "model", "seed"], sort=False).indices.items():
        block = frame.iloc[idx]
        try:
            raw, cal = fit_scores(block, features=features, label=label, seed=derived_seed(int(seed), dataset, model, "risk"))
        except RuntimeError:
            continue
        cal_out[positions[idx]] = cal
        raw_out[positions[idx]] = raw
    result = frame.copy() if out_col in frame else frame
    result[out_col] = cal_out
    if raw_col:
        result[raw_col] = raw_out
    return result


def _fast_certify(gc, gc_failure, thresholds, *, alpha, delta, min_accept):
    """Same decision rule as risk_control.certify_thresholds (largest coverage, then largest threshold)."""
    per = delta / thresholds.size
    best = None
    upper_best = 1.0; accepted_best = 0
    for t in thresholds:
        mask = gc <= t
        n = int(mask.sum())
        if n < min_accept or n == 0:
            continue
        k = int(gc_failure[mask].sum())
        u = _cp_cached(k, n, per)
        if u <= alpha:
            cov = n / gc.size
            if best is None or (cov, t) > best:
                best = (cov, float(t)); upper_best = u; accepted_best = n
    return best, upper_best, accepted_best


def evaluate_certification(candidates: pd.DataFrame, score_col: str, *, alphas: Iterable[float], label: str = "actionable",
                           delta: float = 0.05, min_accept: int = 20, points: int = 5, certifier: Callable | None = None,
                           extra: dict | None = None) -> pd.DataFrame:
    frame = candidates.reset_index(drop=True)
    scores = frame[score_col].to_numpy(float)
    y = frame[label].to_numpy(bool)
    split = frame["split"].to_numpy()
    rows = []
    for (dataset, model, seed, generator), idx in frame.groupby(["dataset", "model", "seed", "generator"], sort=False).indices.items():
        sp = split[idx]
        rc = scores[idx[sp == "risk_cal"]]
        if rc.size == 0 or np.isnan(rc).any():
            continue
        gi = idx[sp == "gate_cal"]; ti = idx[sp == "test"]
        gc, gcf = scores[gi], (~y[gi]).astype(int)
        te, tey = scores[ti], y[ti]
        aurc = actionability_aurc(te, tey) if te.size else float("nan")
        thresholds = fixed_threshold_grid(rc, points=min(int(points), max(2, rc.size)))
        for alpha in alphas:
            if certifier is None:
                best, upper, accepted = _fast_certify(gc, gcf, thresholds, alpha=alpha, delta=delta, min_accept=min_accept)
                thr = best[1] if best else None
                rel = te <= thr if thr is not None else np.zeros(te.size, bool)
                m = selective_metrics(tey, rel)
                r = FamilyResult(m.actionability_coverage, m.useful_recourse_coverage, m.non_actionable_recommendation_rate, m.released,
                                 m.failures_released, m.total, float(thr) if thr is not None else float("nan"), float(upper if thr is not None else 1.0),
                                 int(accepted if thr is not None else 0), int(gc.size), int(thresholds.size), thr is not None)
            else:
                r = certify_family(rc, gc, gcf, te, tey, alpha=alpha, delta=delta, min_accept=min_accept, points=points, certifier=certifier)
            rows.append({"dataset": dataset, "model": model, "seed": int(seed), "generator": generator, "alpha": float(alpha),
                         "aurc": aurc, **r.__dict__, **(extra or {})})
    return pd.DataFrame(rows)


def fidelity_report(run, refit_frame: pd.DataFrame, *, score_col: str = "saa_offline") -> dict:
    """Compare offline scores and SAA_full coverage with the archived pipeline outputs."""
    pred = run.read("risk_predictions.csv", usecols=["dataset", "model", "seed", "alpha", "generator", "instance_id", "risk_score"],
                    filters={"alpha": lambda s: np.isclose(s.astype(float), 0.05)})
    test = refit_frame[refit_frame["split"] == "test"][["dataset", "model", "seed", "generator", "instance_id", score_col]]
    joined = pred.merge(test, on=["dataset", "model", "seed", "generator", "instance_id"], how="inner")
    diff = (joined["risk_score"] - joined[score_col]).abs()
    cert = evaluate_certification(refit_frame, score_col, alphas=(0.05, 0.075, 0.1, 0.15))
    abl = run.read("ablation_results.csv", usecols=["dataset", "model", "seed", "alpha", "generator", "ablation", "coverage", "narr"])
    abl = abl[abl["ablation"] == "SAA_full"]
    comp = abl.merge(cert, on=["dataset", "model", "seed", "generator", "alpha"], how="inner", suffixes=("_archived", "_offline"))
    cov_diff = (comp["coverage_archived"] - comp["coverage_offline"]).abs()
    return {
        "score_rows_compared": int(len(joined)),
        "score_rows_archived": int(len(pred)),
        "score_max_abs_diff": float(diff.max()) if len(diff) else float("nan"),
        "score_rows_abs_diff_gt_1e-9": int((diff > 1e-9).sum()),
        "coverage_families_compared": int(len(comp)),
        "coverage_families_archived": int(len(abl)),
        "coverage_max_abs_diff": float(cov_diff.max()) if len(cov_diff) else float("nan"),
        "coverage_families_mismatch": int((cov_diff > 1e-12).sum()),
        "macro_cov_alpha015_archived_primary": float(comp[np.isclose(comp.alpha, .15) & comp.dataset.isin(__import__("saa_xai.revision.data", fromlist=["PRIMARY"]).PRIMARY)].groupby("dataset").coverage_archived.mean().mean()),
        "macro_cov_alpha015_offline_primary": float(comp[np.isclose(comp.alpha, .15) & comp.dataset.isin(__import__("saa_xai.revision.data", fromlist=["PRIMARY"]).PRIMARY)].groupby("dataset").coverage_offline.mean().mean()),
    }


# ---------------------------------------------------------------------------
# Fast repeated certification with fixed scores (label resampling studies).


def build_family_cache(candidates: pd.DataFrame, score_col: str, *, points: int = 5) -> list[dict]:
    """Precompute, per family, the fixed threshold family and release masks (scores are fixed)."""
    cache = []
    positions = pd.RangeIndex(len(candidates))
    frame = candidates.reset_index(drop=True)
    for (dataset, model, seed, generator), idx in frame.groupby(["dataset", "model", "seed", "generator"], sort=False).indices.items():
        g = frame.iloc[idx]
        split = g["split"].to_numpy()
        rc = g[score_col].to_numpy(float)[split == "risk_cal"]
        if rc.size == 0:
            continue
        thresholds = fixed_threshold_grid(rc, points=min(int(points), max(2, rc.size)))
        gc_idx = idx[split == "gate_cal"]; te_idx = idx[split == "test"]
        gc_s = frame[score_col].to_numpy(float)[gc_idx]; te_s = frame[score_col].to_numpy(float)[te_idx]
        cache.append({"dataset": dataset, "model": model, "seed": int(seed), "generator": generator, "thresholds": thresholds,
                      "gc_idx": gc_idx, "te_idx": te_idx, "gc_masks": np.vstack([gc_s <= t for t in thresholds]) if gc_s.size else np.zeros((thresholds.size, 0), bool),
                      "te_scores": te_s})
    return cache


def certify_cached(cache: list[dict], labels: np.ndarray, *, alpha: float, delta: float = 0.05, min_accept: int = 20) -> pd.DataFrame:
    """Recertify every cached family for one label vector (aligned with the cached frame)."""
    rows = []
    for fam in cache:
        fail = ~labels[fam["gc_idx"]]
        m = fam["thresholds"].size
        per = delta / m
        best = None
        for j, t in enumerate(fam["thresholds"]):
            mask = fam["gc_masks"][j]
            n = int(mask.sum())
            if n < min_accept:
                continue
            k = int(fail[mask].sum())
            if _cp_cached(k, n, per) <= alpha:
                cov = n / mask.size
                if best is None or (cov, t) > best:
                    best = (cov, t)
        te_y = labels[fam["te_idx"]]
        rel = fam["te_scores"] <= best[1] if best else np.zeros(te_y.size, bool)
        released = int(rel.sum())
        rows.append({"dataset": fam["dataset"], "model": fam["model"], "seed": fam["seed"], "generator": fam["generator"], "alpha": alpha,
                     "coverage": released / te_y.size if te_y.size else np.nan,
                     "narr": float(np.mean(~te_y[rel])) if released else np.nan, "released": released})
    return pd.DataFrame(rows)
