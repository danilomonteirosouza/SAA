from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .calibration import make_calibrator
from .risk import ActionabilityRiskModel
from .risk_control import fixed_threshold_grid, certify_thresholds, release_mask
from .metrics import selective_metrics


@dataclass(frozen=True)
class CrossGeneratorResult:
    held_out_generator: str
    alpha: float
    risk: float
    coverage: float
    useful_coverage: float
    upper_bound: float
    threshold: float | None
    transfer_mode: str = "risk_model_unseen_generator_own_riskcal_thresholds"
    narr: float = float("nan")
    threshold_family_size: int = 0
    gate_cal_n: int = 0
    gate_cal_accepted: int = 0
    status: str = "ok"


def _skipped(held_out: str, alpha: float, status: str) -> CrossGeneratorResult:
    nan = float("nan")
    return CrossGeneratorResult(held_out_generator=held_out, alpha=float(alpha), risk=nan, coverage=nan, useful_coverage=nan,
                                upper_bound=nan, threshold=None, narr=nan, status=status)


def leave_one_generator_out(
    *,
    evidence: dict[str, dict[str, np.ndarray]],
    actionable: dict[str, dict[str, np.ndarray]],
    alpha: float,
    delta: float,
    seed: int,
    calibrator_name: str = "platt",
    min_accept: int = 1,
    threshold_points: int = 5,
) -> list[CrossGeneratorResult]:
    """Evaluate risk-model transfer to a generator excluded from fit/risk-cal.

    v0.4.0 protocol (consistent with the main analysis): the failure-risk model
    (assurance-train) and the Platt calibrator (risk-cal) are fitted on the
    source generators only.  The threshold family is then built exactly as in
    the main pipeline -- ``threshold_points`` quantiles plus release-all
    (m <= threshold_points + 1) -- from the *scores* of the held-out
    generator's own risk-cal candidates (no held-out labels are used before
    gate-cal).  Certification uses the held-out generator's gate-cal and the
    frozen rule is applied to its test split.  v0.3.4 used up to 31 quantiles
    from the source generators' risk-cal (m <= 32), which was inconsistent with
    the main analysis.  This is not a zero-shot certificate: the gate is
    certified on target-generator gate-cal data.
    """
    generators=sorted(evidence["test"]); results=[]
    for held_out in generators:
        source=[g for g in generators if g!=held_out]
        if not source: continue
        X_train=np.vstack([evidence["assurance_train"][g] for g in source])
        y_train=np.concatenate([actionable["assurance_train"][g] for g in source])
        X_rc=np.vstack([evidence["risk_cal"][g] for g in source])
        y_rc=np.concatenate([actionable["risk_cal"][g] for g in source])
        if min(len(X_train),len(X_rc),len(evidence["gate_cal"][held_out]),len(evidence["test"][held_out]))==0:
            # Recorded instead of silently dropped (empty source or target split).
            results.append(_skipped(held_out, alpha, "skipped_empty_source_or_target_split"))
            continue
        model=ActionabilityRiskModel(seed=seed).fit(X_train,y_train)
        raw=model.predict_failure_probability(X_rc)
        cal=make_calibrator(calibrator_name,seed=seed).fit(raw,(~y_rc).astype(int))
        X_rc_target=evidence["risk_cal"][held_out]
        if len(X_rc_target)==0:
            results.append(_skipped(held_out, alpha, "skipped_empty_heldout_riskcal"))
            continue
        target_rc=cal.transform(model.predict_failure_probability(X_rc_target))
        thresholds=fixed_threshold_grid(target_rc,points=min(int(threshold_points),max(2,target_rc.size)))
        X_gc=evidence["gate_cal"][held_out]; y_gc=actionable["gate_cal"][held_out]
        gc_score=cal.transform(model.predict_failure_probability(X_gc))
        cert=certify_thresholds(gc_score,(~y_gc).astype(int),thresholds,alpha=alpha,delta=delta,min_accept=min_accept)
        X_test=evidence["test"][held_out]; y_test=actionable["test"][held_out]
        score=cal.transform(model.predict_failure_probability(X_test))
        release=release_mask(score,cert); m=selective_metrics(y_test,release)
        results.append(CrossGeneratorResult(
            held_out_generator=held_out,alpha=float(alpha),risk=m.non_actionable_recommendation_rate,
            coverage=m.actionability_coverage,useful_coverage=m.useful_recourse_coverage,
            upper_bound=cert.upper_risk_bound,threshold=cert.threshold,
            narr=m.non_actionable_recommendation_rate,
            threshold_family_size=len(cert.certificates),
            gate_cal_n=cert.candidates_tested, gate_cal_accepted=cert.accepted,
        ))
    return results
