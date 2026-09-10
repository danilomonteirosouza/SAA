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
    transfer_mode: str = "risk_model_unseen_generator_target_gatecal"


def leave_one_generator_out(
    *,
    evidence: dict[str, dict[str, np.ndarray]],
    actionable: dict[str, dict[str, np.ndarray]],
    alpha: float,
    delta: float,
    seed: int,
    calibrator_name: str = "platt",
    min_accept: int = 1,
) -> list[CrossGeneratorResult]:
    """Evaluate risk-model transfer to a generator excluded from fit/risk-cal.

    The held-out generator is used only for *gate calibration* and final test.
    This keeps the risk model and probability calibrator generator-unseen while
    preserving a valid target-generator finite-sample certificate.  We do not
    mislabel this as a zero-shot certificate.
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
            continue
        model=ActionabilityRiskModel(seed=seed).fit(X_train,y_train)
        raw=model.predict_failure_probability(X_rc)
        cal=make_calibrator(calibrator_name,seed=seed).fit(raw,(~y_rc).astype(int))
        cal_rc=cal.transform(raw)
        thresholds=fixed_threshold_grid(cal_rc,points=min(31,max(5,cal_rc.size)))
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
        ))
    return results
