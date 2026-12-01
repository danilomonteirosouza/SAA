from __future__ import annotations

from dataclasses import asdict
import csv
import json
import math
import os
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .artifacts import ArtifactStore
from .baselines import default_baseline_scorers, load_official_gate_scorer, reachml_aggregate
from .calibration import brier_score, expected_calibration_error, make_calibrator
from .checkpointing import CheckpointKey, CheckpointStore
from .config import Config
from .cross_generator import leave_one_generator_out
from .domains import get_domain, primary_inference_domains
from .evidence import EvidenceVector, PlausibilityModel, build_evidence
from .logging_utils import build_logger, log
from .atomic import atomic_write_json
from .metrics import actionability_aurc, actionability_failure_reduction, risk_coverage_curve, selective_metrics
from .models import make_model
from .oracle import SCMActionabilityOracle
from .recourse import (
    CAREReferenceRecourse,
    CausalMOEAReferenceRecourse,
    CoordinateRecourse,
    FACEReferenceRecourse,
    IndividualizedCausalOracleRecourse,
    ICARMAObjectiveReproduction2026,
    NearestPositiveRecourse,
    load_official_paper_adapter,
    RandomSearchRecourse,
)
from .risk import ActionabilityRiskModel
from .risk_control import GateCertificate, certify_thresholds, fixed_threshold_grid, release_mask
from .rng import derived_seed, numpy_rng
from .runtime import resolve_compute_runtime
from .reporting import generate_reports
from .safety import prepare_fresh_output_root, assert_resume_output_root
from .protocol import validate_protocol_budget
from .splits import stratified_five_way_split
from .statistics import minimum_attainable_one_sided_p
from .inference import compute_run_statistics

EVIDENCE_NAMES = EvidenceVector.names()


OUTPUT_COLUMNS: dict[str, list[str]] = {
    "candidate_recourses.csv": ["dataset","domain_family","oracle_kind","model","seed","split","generator","instance_id","original","proposed","state_delta","action_delta","intervention","target_class"],
    "actionability_evidence.csv": ["dataset","domain_family","oracle_kind","model","seed","split","generator","instance_id", *EVIDENCE_NAMES],
    "actionability_labels.csv": ["dataset","domain_family","oracle_kind","model","seed","split","generator","instance_id","actionable","success_probability","legal","within_budget","valid_fraction","mean_cost","reasons"],
    "risk_predictions.csv": ["dataset","domain_family","oracle_kind","analysis_scope","model","seed","alpha","generator","instance_id","risk_score","risk_cal_brier","risk_cal_ece"],
    "gate_decisions.csv": ["dataset","domain_family","oracle_kind","analysis_scope","model","seed","alpha","generator","instance_id","method","release","actionable","certificate_scope"],
    "risk_coverage.csv": ["dataset","domain_family","oracle_kind","analysis_scope","model","seed","alpha","generator","method","coverage","risk"],
    "baseline_results.csv": ["dataset","domain_family","oracle_kind","analysis_scope","model","seed","alpha","generator","method","narr","coverage","useful_coverage","aurc","failure_reduction","certified_upper_bound","threshold","gate_cal_n","gate_cal_accepted","has_release_region","test_risk_violation"],
    "ablation_results.csv": ["dataset","domain_family","model","seed","alpha","generator","ablation","narr","coverage","useful_coverage","certified_upper_bound","aurc","threshold","gate_cal_accepted"],
    "cross_generator_results.csv": ["dataset","domain_family","model","seed","held_out_generator","alpha","risk","coverage","useful_coverage","upper_bound","threshold","transfer_mode","narr","threshold_family_size","gate_cal_n","gate_cal_accepted","status"],
    "runtime_metrics.csv": ["dataset","domain_family","model","seed","seconds","backend","device","runtime_scope","cuda_eligible","active_provider","last_fallback_reason","fallback_count","fallback_reasons"],
    "certification_results.csv": ["dataset","domain_family","oracle_kind","model","seed","generator","method","alpha","delta","threshold_candidate","accepted","total","failures","empirical_risk","upper_risk_bound","gate_cal_coverage","certified","selected","certification_unit","confidence_scope","threshold_source"],
    "shift_results.csv": ["dataset","domain_family","model","seed","alpha","generator","method","shift_magnitude","narr","coverage","useful_coverage","certificate_transfer","id_certificate_upper_bound"],
    "subgroup_results.csv": ["dataset","domain_family","oracle_kind","analysis_scope","model","seed","alpha","generator","method","group","n","released","narr","coverage","useful_coverage","stratum_definition"],
    "published_baseline_status.csv": ["name","role","publication","implementation_kind","adaptation","exact_external_code"],
    "protocol_power.csv": ["primary_blocks","minimum_attainable_one_sided_p","adequate_for_0_05","primary_domains"],
    "statistical_tests.csv": ["analysis_scope","analysis_role","alpha","metric","comparison","n_blocks","n_nonzero","mean_delta","median_delta","statistic","p_value","wins","losses","ties","p_value_holm"],
    # v0.4.0 (revision) artifacts.
    "candidate_scores.csv": ["dataset","domain_family","oracle_kind","model","seed","split","generator","instance_id","saa_raw","saa"],
    "reachml_responsiveness.csv": ["dataset","domain_family","oracle_kind","model","seed","split","generator","instance_id","n_changed","responsiveness","action_mask","abs_action_delta"],
    "gatecal_scaling_results.csv": ["dataset","domain_family","oracle_kind","analysis_scope","model","seed","alpha","generator","method","gate_cal_cap","gate_cal_n","gate_cal_accepted","threshold","certified_upper_bound","coverage","useful_coverage","narr","threshold_family_size"],
    "statistical_tests_posthoc.csv": ["analysis_scope","analysis_role","family","family_size","alpha","metric","comparison","n_blocks","n_nonzero","mean_delta","median_delta","statistic","p_value","wins","losses","ties","p_value_holm"],
}

PACKAGE_VERSION = "0.4.0"
SCORE_SPLITS = ("assurance_train", "risk_cal", "gate_cal", "test")
# Signal index sets (EvidenceVector order: IF, CC, PL, NE, CA, IR).
_SIG = {"IF": 0, "CC": 1, "PL": 2, "NE": 3, "CA": 4, "IR": 5}


def _ablation_variants() -> list[tuple[str, np.ndarray]]:
    """v0.3.4 leave-one-out ablations plus v0.4.0 joint/overlap ablations (R1.7, R3.M4)."""
    all_idx = list(range(len(EVIDENCE_NAMES)))
    variants: list[tuple[str, np.ndarray]] = [("SAA_full", np.arange(len(EVIDENCE_NAMES)))]
    variants += [(f"no_{name}", np.asarray([i for i in all_idx if i != j], dtype=int)) for j, name in enumerate(EVIDENCE_NAMES)]
    def keep(*names):
        return np.asarray(sorted(_SIG[n] for n in names), dtype=int)
    def drop(*names):
        removed = {_SIG[n] for n in names}
        return np.asarray([i for i in all_idx if i not in removed], dtype=int)
    variants += [
        ("only_CC_PL_NE", keep("CC", "PL", "NE")),   # == without {IF, CA, IR}
        ("only_IF_CA_IR", keep("IF", "CA", "IR")),
        ("no_IF_CA", drop("IF", "CA")),
        ("no_IF_IR", drop("IF", "IR")),
        ("no_CA_IR", drop("CA", "IR")),
    ]
    variants += [(f"only_{name}", np.asarray([j], dtype=int)) for j, name in enumerate(EVIDENCE_NAMES)]
    return variants


def rule_if_ca_ir_score(evidence: np.ndarray, *, ir_threshold: float = 0.80) -> np.ndarray:
    """Deterministic overlap rule IF=1 and CA>=exp(-1) and IR>=0.80 (0 = release, 1 = withhold)."""
    E = np.asarray(evidence, dtype=float)
    if E.ndim != 2 or (E.size and E.shape[1] != len(EVIDENCE_NAMES)):
        raise ValueError("evidence must have shape (n, 6)")
    if E.shape[0] == 0:
        return np.empty(0, dtype=float)
    ok = (E[:, _SIG["IF"]] >= 1.0 - 1e-12) & (E[:, _SIG["CA"]] >= math.exp(-1.0) - 1e-12) & (E[:, _SIG["IR"]] >= ir_threshold - 1e-12)
    return np.where(ok, 0.0, 1.0)


def signals_mean_score(evidence: np.ndarray) -> np.ndarray:
    """Unsupervised signal aggregate 1 - mean(6 signals) (lower is safer; R3.M1 stage a)."""
    E = np.asarray(evidence, dtype=float)
    if E.shape[0] == 0:
        return np.empty(0, dtype=float)
    return 1.0 - np.mean(E, axis=1)


def _frame_from_records(filename: str, records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a parseable CSV frame even when a result family has no rows."""
    frame = pd.DataFrame(records)
    expected = OUTPUT_COLUMNS.get(filename, [])
    if frame.empty and len(frame.columns) == 0:
        return pd.DataFrame(columns=expected)
    for column in expected:
        if column not in frame.columns:
            frame[column] = pd.Series(dtype=object)
    ordered = expected + [c for c in frame.columns if c not in expected]
    return frame.loc[:, ordered]


def _read_existing_records(path) -> list[dict[str, Any]]:
    """Treat empty/truncated result CSVs as incomplete resume artifacts."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return pd.read_csv(path).to_dict(orient="records")
    except pd.errors.EmptyDataError:
        return []


def _resume_block_key(dataset: str, model: str, seed: int) -> CheckpointKey:
    """Synthetic checkpoint key for a fully persisted dataset/model/seed block."""
    return CheckpointKey(dataset, model, int(seed), "__block__", -1.0)


def _runtime_block_index(path) -> set[tuple[str, str, int]]:
    """Read only the tiny key projection needed to validate legacy block completion."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    out: set[tuple[str, str, int]] = set()
    try:
        for chunk in pd.read_csv(path, usecols=["dataset", "model", "seed"], chunksize=100_000):
            for dataset, model, seed in chunk.itertuples(index=False, name=None):
                out.add((str(dataset), str(model), int(seed)))
    except (pd.errors.EmptyDataError, ValueError):
        return set()
    return out


def _clear_pending_rows(rows: dict[str, list[dict[str, Any]]]) -> None:
    for values in rows.values():
        values.clear()


def _resume_transaction_path(store: ArtifactStore):
    return store.manifests / "resume_append_transaction.json"


def _checkpoint_key_from_dict(raw: dict[str, Any]) -> CheckpointKey:
    return CheckpointKey(
        dataset=str(raw["dataset"]),
        model=str(raw["model"]),
        seed=int(raw["seed"]),
        generator=str(raw["generator"]),
        alpha=float(raw["alpha"]),
    )


def _recover_resume_append_transaction(store: ArtifactStore, checkpoint_store: CheckpointStore) -> str | None:
    """Recover a crash during append without duplicating or truncating committed rows.

    The journal is written before any CSV append. If its checkpoint was not
    committed, every touched CSV is truncated to its exact pre-transaction byte
    size. If the checkpoint is complete, the append was committed and only the
    stale journal is removed.
    """
    journal = _resume_transaction_path(store)
    if not journal.exists():
        return None
    try:
        payload = json.loads(journal.read_text(encoding="utf-8"))
        key = _checkpoint_key_from_dict(dict(payload["checkpoint_key"]))
        targets = dict(payload.get("targets", {}))
    except Exception as error:
        raise RuntimeError(f"Resume transaction journal is unreadable: {journal}") from error
    if checkpoint_store.is_complete(key):
        journal.unlink(missing_ok=True)
        return f"committed:{key.slug()}"
    for filename, meta in targets.items():
        if filename not in OUTPUT_COLUMNS:
            raise RuntimeError(f"Unsafe filename in resume transaction journal: {filename}")
        path = store.csv / filename
        existed = bool(meta.get("existed", False))
        size = int(meta.get("size", 0))
        if existed:
            if not path.exists():
                raise RuntimeError(f"Cannot roll back missing CSV referenced by resume journal: {path}")
            current = path.stat().st_size
            if current < size:
                raise RuntimeError(f"Cannot roll back {path}: current size {current} is smaller than recorded size {size}")
            with path.open("r+b") as handle:
                handle.truncate(size)
                handle.flush()
                os.fsync(handle.fileno())
        else:
            path.unlink(missing_ok=True)
    journal.unlink(missing_ok=True)
    return f"rolled_back:{key.slug()}"


def _resume_append_and_checkpoint(
    *,
    store: ArtifactStore,
    checkpoint_store: CheckpointStore,
    rows: dict[str, list[dict[str, Any]]],
    filenames: list[str],
    key: CheckpointKey,
    checkpoint_payload: dict[str, Any] | None = None,
) -> None:
    """Append pending resume rows with a crash-recoverable journal, then checkpoint."""
    frames: dict[str, pd.DataFrame] = {}
    targets: dict[str, dict[str, Any]] = {}
    for filename in filenames:
        if not rows.get(filename):
            continue
        frame = _frame_from_records(filename, rows[filename])
        if not frame.empty:
            frame = frame.drop_duplicates()
        if frame.empty:
            continue
        path = store.csv / filename
        if path.exists() and path.stat().st_size > 0:
            # Appending must follow the existing header exactly; otherwise a
            # different dict insertion order would silently misalign columns.
            with path.open("r", encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle), [])
            if header:
                extra = [c for c in frame.columns if c not in header]
                if extra:
                    raise RuntimeError(f"Cannot append to {path}: new columns {extra} are absent from the existing header")
                frame = frame.reindex(columns=header)
        frames[filename] = frame
        targets[filename] = {"existed": path.exists(), "size": int(path.stat().st_size) if path.exists() else 0}
    journal = _resume_transaction_path(store)
    atomic_write_json(journal, {
        "status": "append_pending",
        "checkpoint_key": asdict(key),
        "targets": targets,
    })
    try:
        for filename, frame in frames.items():
            path = store.csv / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not path.exists() or path.stat().st_size == 0
            with path.open("a", encoding="utf-8", newline="") as handle:
                frame.to_csv(handle, index=False, header=write_header)
                handle.flush()
                os.fsync(handle.fileno())
        checkpoint_store.mark_complete(key, checkpoint_payload or {})
        journal.unlink(missing_ok=True)
        _clear_pending_rows(rows)
    except Exception:
        _recover_resume_append_transaction(store, checkpoint_store)
        raise


def _generator_factory(exp: dict[str, Any], domain):
    settings = dict(exp.get("generator_settings", {}))
    requested = list(exp.get("generators", ["random_search", "nearest_positive", "coordinate"]))
    registry = {
        "random_search": lambda: RandomSearchRecourse(
            n_candidates=int(settings.get("random_candidates", 128)),
            mutation_scale=float(settings.get("random_mutation_scale", 0.30)),
        ),
        "nearest_positive": NearestPositiveRecourse,
        "coordinate": lambda: CoordinateRecourse(max_steps=int(settings.get("coordinate_steps", 36))),
        "face_reference": lambda: FACEReferenceRecourse(k_neighbors=int(settings.get("face_neighbors", 12))),
        "care_reference": lambda: CAREReferenceRecourse(
            n_candidates=int(settings.get("care_population", 96)),
            rounds=int(settings.get("care_generations", 4)),
        ),
        "individualized_causal_oracle": lambda: IndividualizedCausalOracleRecourse(
            scm=domain.scm, n_candidates=int(settings.get("causal_oracle_candidates", 256))
        ),
        "causal_moea_reference": lambda: CausalMOEAReferenceRecourse(
            scm=domain.scm,
            population=int(settings.get("moea_population", 64)),
            generations=int(settings.get("moea_generations", 4)),
        ),
        "icarma_objective_reproduction_2026": lambda: ICARMAObjectiveReproduction2026(
            scm=domain.scm,
            n_candidates=int(settings.get("icarma_candidates", 128)),
            actionable_fraction=float(settings.get("icarma_actionable_fraction", 0.75)),
            preference_sigma=float(settings.get("icarma_preference_sigma", 0.35)),
        ),
    }
    external_specs = {str(item.get("name")): dict(item) for item in exp.get("official_generator_plugins", [])}
    overlap = set(external_specs) & set(registry)
    if overlap:
        raise ValueError(f"Official generator plugin names collide with built-ins: {sorted(overlap)}")
    unknown = sorted(set(requested) - set(registry) - set(external_specs))
    if unknown:
        raise ValueError(f"Unknown recourse generators: {unknown}")
    result=[]
    for name in requested:
        result.append(registry[name]() if name in registry else load_official_paper_adapter(external_specs[name]))
    return result


def _candidate_bundle(
    *, split_name: str, indices: np.ndarray, X: np.ndarray, model, generators, domain,
    plausibility, seed: int, oracle_samples: int, oracle_success_threshold: float,
    robustness_samples: int, max_instances: int | None, timers: dict[str, float] | None = None,
):
    timers = timers if timers is not None else {}
    by_generator: dict[str, dict[str, Any]] = {}
    predicted = model.predict(X[np.asarray(indices, dtype=int)]) if len(indices) else np.empty(0, dtype=int)
    selected = [int(i) for i, pred in zip(indices, predicted) if int(pred) == 0]
    if max_instances is not None:
        selected = selected[: int(max_instances)]
    oracle = SCMActionabilityOracle(
        domain.scm, model, domain.context, n_samples=oracle_samples,
        success_threshold=oracle_success_threshold,
    )
    for generator in generators:
        candidates, evidence_rows, actionable, outcomes = [], [], [], []
        for index in selected:
            instance_id = f"{split_name}:{index}"
            t0 = time.perf_counter()
            candidate = generator.generate(
                X[index], model=model, context=domain.context, target_class=1,
                rng=numpy_rng(seed, split_name, generator.name, index, "generator"),
                instance_id=instance_id,
            )
            t1 = time.perf_counter()
            outcome = oracle.evaluate(candidate, numpy_rng(seed, split_name, generator.name, index, "oracle"))
            t2 = time.perf_counter()
            evidence = build_evidence(
                candidate, model=model, context=domain.context, scm=domain.scm,
                plausibility=plausibility,
                rng=numpy_rng(seed, split_name, generator.name, index, "evidence"),
                robustness_samples=robustness_samples,
            )
            t3 = time.perf_counter()
            timers["seconds_generation"] = timers.get("seconds_generation", 0.0) + (t1 - t0)
            timers["seconds_oracle"] = timers.get("seconds_oracle", 0.0) + (t2 - t1)
            timers["seconds_evidence"] = timers.get("seconds_evidence", 0.0) + (t3 - t2)
            candidates.append(candidate); evidence_rows.append(evidence.as_array())
            actionable.append(outcome.actionable); outcomes.append(outcome)
        by_generator[generator.name] = {
            "candidates": candidates,
            "evidence": np.vstack(evidence_rows) if evidence_rows else np.empty((0, len(EVIDENCE_NAMES))),
            "actionable": np.asarray(actionable, dtype=bool),
            "outcomes": outcomes,
        }
    return by_generator


def _pool(bundle: dict[str, dict[str, Any]], key: str, generators: Iterable[str] | None = None):
    names = list(generators) if generators is not None else sorted(bundle)
    arrays = [bundle[name][key] for name in names if name in bundle and len(bundle[name][key])]
    if not arrays:
        return np.empty((0, len(EVIDENCE_NAMES))) if key == "evidence" else np.empty((0,), dtype=bool)
    return np.vstack(arrays) if key == "evidence" else np.concatenate(arrays)


def _fit_risk_and_calibrator(split_bundles, *, seed: int, calibrator_name: str, columns: np.ndarray | None = None):
    X_train = _pool(split_bundles["assurance_train"], "evidence")
    y_train = _pool(split_bundles["assurance_train"], "actionable")
    X_rc = _pool(split_bundles["risk_cal"], "evidence")
    y_rc = _pool(split_bundles["risk_cal"], "actionable")
    if min(X_train.shape[0], X_rc.shape[0]) == 0:
        raise RuntimeError("Insufficient candidates in assurance_train or risk_cal")
    columns = np.arange(X_train.shape[1]) if columns is None else np.asarray(columns, dtype=int)
    risk_model = ActionabilityRiskModel(seed=seed).fit(X_train[:, columns], y_train)
    raw_rc = risk_model.predict_failure_probability(X_rc[:, columns])
    calibrator = make_calibrator(calibrator_name, seed=seed).fit(raw_rc, (~y_rc).astype(int))
    calibrated_rc = calibrator.transform(raw_rc)
    calibration = {
        "risk_cal_brier": brier_score(calibrated_rc, (~y_rc).astype(int)),
        "risk_cal_ece": expected_calibration_error(calibrated_rc, (~y_rc).astype(int)),
    }
    return risk_model, calibrator, columns, calibration


def _generator_certificate(*, generator_name: str, split_bundles, risk_model, calibrator, columns, alpha, delta, min_accept, threshold_points: int = 5):
    # The threshold family is fixed on this generator's independent risk-cal
    # split. This matches the per-generator gate-cal certificate and gives SAA
    # the same threshold-selection opportunity as generator-specific baselines.
    risk_content = split_bundles["risk_cal"][generator_name]
    risk_scores = calibrator.transform(risk_model.predict_failure_probability(risk_content["evidence"][:, columns]))
    thresholds = fixed_threshold_grid(risk_scores, points=min(int(threshold_points), max(2, risk_scores.size)))
    content = split_bundles["gate_cal"][generator_name]
    scores = calibrator.transform(risk_model.predict_failure_probability(content["evidence"][:, columns]))
    failure = (~content["actionable"]).astype(int)
    cert = certify_thresholds(scores, failure, thresholds, alpha=alpha, delta=delta, min_accept=min_accept)
    return cert, scores


def _certify_scores(rc_score, gc_score, gc_failure, *, alpha, delta, min_accept, threshold_points):
    """Generator-specific risk-cal threshold family + gate-cal certificate (same rule as SAA)."""
    rc_score = np.asarray(rc_score, dtype=float)
    thresholds = fixed_threshold_grid(rc_score, points=min(int(threshold_points), max(2, rc_score.size)))
    cert = certify_thresholds(np.asarray(gc_score, dtype=float), np.asarray(gc_failure, dtype=int), thresholds, alpha=alpha, delta=delta, min_accept=min_accept)
    return thresholds, cert


def _revision_method_plan(*, comparator_names, has_reachml, reachml_aggregations, unsupervised, supervised):
    """Names of the v0.4.0 derived unsupervised scores and supervised comparators.

    Derived scores (lower is safer): ``reachml_agg_<agg>`` (R1.6; ``max`` is
    the official comparator itself and is not duplicated), ``rule_if_ca_ir``
    (R1.7 deterministic overlap rule) and ``signals_mean_unsupervised``
    (R3.M1 signals-only stage).  Supervised comparators (R1.5, R3.M3) use the
    SAA pipeline with the listed scores as covariates.
    """
    derived: list[str] = []
    if unsupervised:
        if has_reachml:
            derived += [f"reachml_agg_{a}" for a in reachml_aggregations if a != "max"]
        derived += ["rule_if_ca_ir", "signals_mean_unsupervised"]
    specs: list[tuple[str, list[str]]] = []
    if supervised and comparator_names:
        specs += [(f"sup__{c}", [c]) for c in comparator_names]
        specs += [(f"sup__{d}", [d]) for d in derived if d.startswith("reachml_agg_")]
        specs.append(("sup__all_comparators", list(comparator_names)))
        specs.append(("sup__saa_plus_all", ["__evidence__", *comparator_names]))
    return derived, specs


def _revision_scores(*, split_bundles, generator_names, baseline_score_cache, reachml_raw, derived_names,
                     supervised_specs, comparator_names, seed, dataset, model_name, calibrator_name):
    """Per-candidate scores for every revision method: {method: {generator: {split: scores}}}."""
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for name in derived_names:
        out[name] = {}
        for g in generator_names:
            out[name][g] = {}
            for sp in SCORE_SPLITS:
                content = split_bundles[sp][g]
                cands = content["candidates"]
                if name.startswith("reachml_agg_"):
                    R = reachml_raw[g][sp]
                    if len(cands) == 0:
                        out[name][g][sp] = np.empty(0, dtype=float); continue
                    mask = np.vstack([c.action_mask for c in cands])
                    delta_abs = np.vstack([np.abs(c.action_delta) for c in cands])
                    out[name][g][sp] = reachml_aggregate(R, mask, delta_abs, name[len("reachml_agg_"):])
                elif name == "rule_if_ca_ir":
                    out[name][g][sp] = rule_if_ca_ir_score(content["evidence"])
                elif name == "signals_mean_unsupervised":
                    out[name][g][sp] = signals_mean_score(content["evidence"])
                else:
                    raise ValueError(f"Unknown derived score {name}")

    def features(spec_features, g, sp):
        cols = []
        n = len(split_bundles[sp][g]["actionable"])
        for f in spec_features:
            if f == "__evidence__":
                cols.append(np.asarray(split_bundles[sp][g]["evidence"], dtype=float).reshape(n, -1))
            elif f in comparator_names:
                cols.append(np.asarray(baseline_score_cache[g][f][sp], dtype=float).reshape(n, 1))
            else:
                cols.append(np.asarray(out[f][g][sp], dtype=float).reshape(n, 1))
        return np.hstack(cols) if cols else np.empty((n, 0))

    for name, spec_features in supervised_specs:
        X_tr = np.vstack([features(spec_features, g, "assurance_train") for g in generator_names])
        y_tr = np.concatenate([split_bundles["assurance_train"][g]["actionable"] for g in generator_names])
        X_rc = np.vstack([features(spec_features, g, "risk_cal") for g in generator_names])
        y_rc = np.concatenate([split_bundles["risk_cal"][g]["actionable"] for g in generator_names])
        if min(X_tr.shape[0], X_rc.shape[0]) == 0:
            continue
        sup_seed = derived_seed(seed, dataset, model_name, "supervised", name)
        rm = ActionabilityRiskModel(seed=sup_seed).fit(X_tr, y_tr)
        cal = make_calibrator(calibrator_name, seed=sup_seed).fit(rm.predict_failure_probability(X_rc), (~y_rc).astype(int))
        out[name] = {}
        for g in generator_names:
            out[name][g] = {}
            for sp in SCORE_SPLITS:
                F = features(spec_features, g, sp)
                out[name][g][sp] = cal.transform(rm.predict_failure_probability(F)) if F.shape[0] else np.empty(0, dtype=float)
    return out


def _persist_revision_records(*, dataset, domain, model_name, seed, split_bundles, generator_names, risk_model,
                              calibrator, columns, baseline_score_cache, revision_scores, reachml_raw,
                              score_rows, reachml_rows):
    """Persist per-candidate scores of SAA, all comparators and revision methods (all splits)."""
    for sp in SCORE_SPLITS:
        for g in generator_names:
            content = split_bundles[sp][g]
            n = len(content["candidates"])
            if n == 0:
                continue
            raw = risk_model.predict_failure_probability(content["evidence"][:, columns])
            cal = calibrator.transform(raw)
            per_method = {name: baseline_score_cache[g][name][sp] for name in baseline_score_cache[g]}
            per_method.update({name: revision_scores[name][g][sp] for name in revision_scores})
            R = reachml_raw.get(g, {}).get(sp)
            for i, candidate in enumerate(content["candidates"]):
                common = {"dataset": dataset, "domain_family": domain.domain_family, "oracle_kind": domain.oracle_kind,
                          "model": model_name, "seed": seed, "split": sp, "generator": g, "instance_id": candidate.instance_id}
                row = {**common, "saa_raw": float(raw[i]), "saa": float(cal[i])}
                for name, values in per_method.items():
                    row[name] = float(values[i])
                score_rows.append(row)
                if R is not None:
                    mask = candidate.action_mask
                    reachml_rows.append({**common, "n_changed": int(mask.sum()),
                                         "responsiveness": json.dumps([float(v) for v in R[i]]),
                                         "action_mask": json.dumps([int(v) for v in mask]),
                                         "abs_action_delta": json.dumps([float(abs(v)) for v in candidate.action_delta])})


def _cert_rows(base: dict[str, Any], method: str, cert: GateCertificate) -> list[dict[str, Any]]:
    rows = []
    for item in cert.certificates:
        rows.append({
            **base, "method": method, "alpha": cert.alpha, "delta": cert.delta,
            "threshold_candidate": item.threshold, "accepted": item.accepted, "total": item.total,
            "failures": item.failures, "empirical_risk": item.empirical_risk,
            "upper_risk_bound": item.upper_risk_bound, "gate_cal_coverage": item.coverage,
            "certified": item.certified, "selected": cert.threshold is not None and np.isclose(item.threshold, cert.threshold),
            "certification_unit": "original_instance_within_generator",
            "confidence_scope": "within_generator_alpha_threshold_family",
            "threshold_source": "generator_specific_risk_cal",
        })
    return rows


def _group_labels(candidates, median: float) -> np.ndarray:
    return np.asarray(["low_first_feature" if c.original[0] <= median else "high_first_feature" for c in candidates], dtype=object)


def _method_row(base, method, y, scores, release, cert: GateCertificate | None, alpha: float):
    m = selective_metrics(y, release)
    narr = m.non_actionable_recommendation_rate
    return {
        **base, "method": method, "narr": narr, "coverage": m.actionability_coverage,
        "useful_coverage": m.useful_recourse_coverage,
        "aurc": actionability_aurc(scores, y) if scores is not None and len(scores) else float("nan"),
        "failure_reduction": actionability_failure_reduction(y, release),
        "certified_upper_bound": cert.upper_risk_bound if cert else float("nan"),
        "threshold": cert.threshold if cert and cert.threshold is not None else float("nan"),
        "gate_cal_n": cert.candidates_tested if cert else 0,
        "gate_cal_accepted": cert.accepted if cert else 0,
        "has_release_region": bool(cert.has_release_region) if cert else True,
        "test_risk_violation": bool(narr > alpha) if np.isfinite(narr) else np.nan,
    }


def _persist_candidate_records(dataset, domain, model_name, seed, split_bundles, candidate_rows, evidence_rows, label_rows):
    for split_name, bundle in split_bundles.items():
        for generator_name, content in bundle.items():
            for i, candidate in enumerate(content["candidates"]):
                outcome = content["outcomes"][i]; evidence = content["evidence"][i]
                common = {
                    "dataset": dataset, "domain_family": domain.domain_family, "oracle_kind": domain.oracle_kind,
                    "model": model_name, "seed": seed, "split": split_name,
                    "generator": generator_name, "instance_id": candidate.instance_id,
                }
                candidate_rows.append({**common, "original": json.dumps(candidate.original.tolist()), "proposed": json.dumps(candidate.proposed.tolist()), "state_delta": json.dumps(candidate.delta.tolist()), "action_delta": json.dumps(candidate.action_delta.tolist()), "intervention": json.dumps({str(k): float(v) for k,v in candidate.intervention_dict().items()}, sort_keys=True), "target_class": candidate.target_class})
                evidence_rows.append({**common, **{name: float(value) for name, value in zip(EVIDENCE_NAMES, evidence)}})
                label_rows.append({**common, "actionable": bool(outcome.actionable), "success_probability": outcome.success_probability, "legal": outcome.legal, "within_budget": outcome.within_budget, "valid_fraction": outcome.valid_fraction, "mean_cost": outcome.mean_cost, "reasons": "|".join(outcome.reasons)})


def _evaluate_subgroups(*, base, method, candidates, y, release, median, rows):
    groups = _group_labels(candidates, median)
    for group in sorted(set(groups)):
        mask = groups == group
        metrics = selective_metrics(y[mask], release[mask])
        rows.append({**base, "method": method, "group": group, "n": int(mask.sum()), "released": int(release[mask].sum()), "narr": metrics.non_actionable_recommendation_rate, "coverage": metrics.actionability_coverage, "useful_coverage": metrics.useful_recourse_coverage, "stratum_definition": "first_feature_median_diagnostic"})


def _minimum_p_record(primary_domains: list[str]) -> dict[str, Any]:
    n = len(primary_domains)
    return {"primary_blocks": n, "minimum_attainable_one_sided_p": minimum_attainable_one_sided_p(n), "adequate_for_0_05": minimum_attainable_one_sided_p(n) < 0.05, "primary_domains": "|".join(primary_domains)}


def _build_resume_alpha_artifact_index(csv_dir) -> dict[str, dict[tuple[str, str, int, float], set[str]]]:
    """Build a compact, low-memory index of checkpoint-critical alpha artifacts.

    Large CSVs are streamed in chunks and only key columns are read. The index
    retains a set of generators per dataset/model/seed/alpha and is small even
    when gate_decisions.csv contains millions of instance-level rows.
    """
    specs = {
        "baseline_results.csv": ("method", "SAA"),
        "certification_results.csv": ("method", "SAA"),
        "risk_predictions.csv": (None, None),
        "gate_decisions.csv": ("method", "SAA"),
        "ablation_results.csv": ("ablation", "SAA_full"),
    }
    result: dict[str, dict[tuple[str, str, int, float], set[str]]] = {name: {} for name in specs}
    base_cols = ["dataset", "model", "seed", "alpha", "generator"]
    for filename, (filter_col, filter_value) in specs.items():
        path = csv_dir / filename
        if not path.exists() or path.stat().st_size == 0:
            continue
        usecols = base_cols + ([filter_col] if filter_col else [])
        try:
            reader = pd.read_csv(path, usecols=usecols, chunksize=250_000)
            for chunk in reader:
                if filter_col is not None:
                    chunk = chunk[chunk[filter_col] == filter_value]
                if chunk.empty:
                    continue
                keys = result[filename]
                for dataset, model, seed, alpha, generator in chunk[base_cols].itertuples(index=False, name=None):
                    key = (str(dataset), str(model), int(seed), float(alpha))
                    keys.setdefault(key, set()).add(str(generator))
        except (pd.errors.EmptyDataError, ValueError):
            continue
    return result


def _resume_alpha_artifacts_complete(
    index: dict[str, dict[tuple[str, str, int, float], set[str]]],
    *, dataset: str, model: str, seed: int, alpha: float, generators: list[str],
) -> bool:
    """Check checkpoint-critical artifacts without materializing historical CSVs."""
    expected = set(map(str, generators))
    key = (str(dataset), str(model), int(seed), float(alpha))
    required = (
        "baseline_results.csv", "certification_results.csv", "risk_predictions.csv",
        "gate_decisions.csv", "ablation_results.csv",
    )
    return all(index.get(filename, {}).get(key, set()) == expected for filename in required)


def _resume_alpha_has_any_artifacts(
    index: dict[str, dict[tuple[str, str, int, float], set[str]]],
    *, dataset: str, model: str, seed: int, alpha: float,
) -> bool:
    key = (str(dataset), str(model), int(seed), float(alpha))
    return any(bool(family.get(key, set())) for family in index.values())


def _drop_resume_alpha_from_index(
    index: dict[str, dict[tuple[str, str, int, float], set[str]]],
    *, dataset: str, model: str, seed: int, alpha: float,
) -> None:
    key = (str(dataset), str(model), int(seed), float(alpha))
    for family in index.values():
        family.pop(key, None)


def _register_resume_alpha_in_index(
    index: dict[str, dict[tuple[str, str, int, float], set[str]]],
    *, dataset: str, model: str, seed: int, alpha: float, generators: list[str],
) -> None:
    key = (str(dataset), str(model), int(seed), float(alpha))
    expected = set(map(str, generators))
    for family in index.values():
        family[key] = set(expected)


def _purge_resume_alpha_rows(store: ArtifactStore, *, dataset: str, model: str, seed: int, alpha: float) -> None:
    """Remove one incomplete alpha transaction from existing CSVs before repair.

    This path is used only when a checkpoint/artifact mismatch is detected. It
    streams CSV rows and preserves every unrelated block, preventing duplicate
    rows when the damaged alpha is recomputed.
    """
    alpha_files = (
        "risk_predictions.csv", "gate_decisions.csv", "risk_coverage.csv",
        "baseline_results.csv", "ablation_results.csv", "cross_generator_results.csv",
        "certification_results.csv", "shift_results.csv", "subgroup_results.csv",
        "gatecal_scaling_results.csv",
    )
    for filename in alpha_files:
        path = store.csv / filename
        if not path.exists() or path.stat().st_size == 0:
            continue
        temporary = path.with_name(f".{path.name}.resume-repair.tmp")
        removed = 0
        try:
            with path.open("r", encoding="utf-8", newline="") as src, temporary.open("w", encoding="utf-8", newline="") as dst:
                reader = csv.reader(src)
                writer = csv.writer(dst)
                try:
                    header = next(reader)
                except StopIteration:
                    continue
                writer.writerow(header)
                positions = {name: header.index(name) for name in ("dataset", "model", "seed", "alpha") if name in header}
                if len(positions) != 4:
                    raise RuntimeError(f"Resume repair cannot identify alpha keys in {path}")
                for row in reader:
                    try:
                        same = (
                            row[positions["dataset"]] == str(dataset)
                            and row[positions["model"]] == str(model)
                            and int(float(row[positions["seed"]])) == int(seed)
                            and np.isclose(float(row[positions["alpha"]]), float(alpha))
                        )
                    except Exception:
                        same = False
                    if same:
                        removed += 1
                    else:
                        writer.writerow(row)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _purge_resume_runtime_row(store: ArtifactStore, *, dataset: str, model: str, seed: int) -> None:
    path = store.csv / "runtime_metrics.csv"
    if not path.exists() or path.stat().st_size == 0:
        return
    temporary = path.with_name(f".{path.name}.resume-repair.tmp")
    try:
        with path.open("r", encoding="utf-8", newline="") as src, temporary.open("w", encoding="utf-8", newline="") as dst:
            reader = csv.reader(src); writer = csv.writer(dst)
            try:
                header = next(reader)
            except StopIteration:
                return
            writer.writerow(header)
            positions = {name: header.index(name) for name in ("dataset", "model", "seed") if name in header}
            if len(positions) != 3:
                raise RuntimeError(f"Resume repair cannot identify block keys in {path}")
            for row in reader:
                try:
                    same = (
                        row[positions["dataset"]] == str(dataset)
                        and row[positions["model"]] == str(model)
                        and int(float(row[positions["seed"]])) == int(seed)
                    )
                except Exception:
                    same = False
                if not same:
                    writer.writerow(row)
            dst.flush(); os.fsync(dst.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_experiment(config: Config, *, resume: bool = False, hard_exit: bool = False, shard: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the protocol.

    ``shard`` optionally restricts execution to subsets of ``domains``,
    ``models`` and ``seeds`` *without* changing the scientific configuration or
    its fingerprint.  Shards write to separate output roots and are combined by
    :func:`saa_xai.merge.merge_shards`, which recomputes statistics and reports
    over the union.  Every block is computed exactly as in an unsharded run
    because all randomness is derived from (seed, dataset, model, ...) keys.
    """
    exp = config.experiment
    shard = dict(shard or {})
    fingerprint=config.scientific_fingerprint
    output_root=config.output_root
    # Fail all publication/runtime preflight checks before touching an output tree.
    if config.profile == "full" and bool(exp.get("publication_protocol", False)):
        validate_protocol_budget(exp)
        from .publication import assert_publication_runtime_ready
        assert_publication_runtime_ready(config)
    if resume:
        output_root = assert_resume_output_root(output_root)
    else:
        output_root = prepare_fresh_output_root(output_root, scientific_fingerprint=fingerprint)
    context_path=output_root/"manifests"/"run_context.json"
    if resume:
        if not context_path.exists():
            raise RuntimeError("Cannot resume without run_context.json; start a fresh run instead")
        try:
            previous=json.loads(context_path.read_text(encoding="utf-8"))
        except Exception as error:
            raise RuntimeError("Cannot resume: run_context.json is unreadable") from error
        if previous.get("scientific_fingerprint") != fingerprint:
            raise RuntimeError("Cannot resume: configuration fingerprint differs from the existing run")
    store = ArtifactStore(output_root)
    atomic_write_json(store.manifests/"run_context.json", {
        "scientific_fingerprint":fingerprint, "config":str(config.path), "profile":config.profile
    })
    logger = build_logger(store.logs)
    log(logger, "START", f"profile={config.profile} config={config.path} output_root={output_root} resume={resume}")
    log(logger, "CONFIG", f"fingerprint={fingerprint}")
    if config.profile == "full" and bool(exp.get("publication_protocol", False)):
        log(logger, "PREFLIGHT", "publication dependency/runtime contract and compute budget passed before output preparation")
    runtime = resolve_compute_runtime(config.compute)
    log(logger, "RUNTIME", f"backend={runtime.backend} requested={runtime.requested_backend} device={runtime.device_name} cuda_available={runtime.cuda_available} allow_cpu_fallback={runtime.allow_cpu_fallback} fallback_reason={runtime.fallback_reason} torch={runtime.torch_version} torch_cuda={runtime.cuda_version}")
    log(logger, "RUNTIME_MEMORY", json.dumps(runtime.memory_snapshot(), sort_keys=True))
    checkpoint_store = CheckpointStore(store.checkpoints, run_fingerprint=fingerprint)
    start = time.time()

    filenames = [
        "candidate_recourses.csv", "actionability_evidence.csv", "actionability_labels.csv",
        "risk_predictions.csv", "gate_decisions.csv", "risk_coverage.csv", "baseline_results.csv",
        "ablation_results.csv", "cross_generator_results.csv", "runtime_metrics.csv",
        "certification_results.csv", "shift_results.csv", "subgroup_results.csv",
        "published_baseline_status.csv", "protocol_power.csv",
        "candidate_scores.csv", "reachml_responsiveness.csv", "gatecal_scaling_results.csv",
    ]
    # Resume never materializes the multi-GB historical CSVs into Python objects.
    # Existing files remain authoritative and new rows are appended through a
    # crash-recoverable journal after each completed alpha/block.
    rows: dict[str, list[dict[str, Any]]] = {filename: [] for filename in filenames}
    runtime_blocks = _runtime_block_index(store.csv / "runtime_metrics.csv") if resume else set()
    resume_artifact_index = _build_resume_alpha_artifact_index(store.csv) if resume else {}
    if resume:
        recovery = _recover_resume_append_transaction(store, checkpoint_store)
        if recovery is not None:
            log(logger, "RESUME_RECOVERY", recovery)

    # v0.4.0: fresh runs use the same crash-recoverable append journal as
    # resume.  v0.3.4 rewrote every CSV from an ever-growing in-memory list at
    # each alpha, which is quadratic in I/O and holds all rows in memory.

    domains = list(exp.get("domains", ["credit_scm"]))
    model_names = list(exp.get("models", ["logistic"]))
    seeds = [int(s) for s in exp["seeds"]]
    all_domains = list(domains)
    if shard.get("domains"):
        unknown = sorted(set(map(str, shard["domains"])) - set(domains))
        if unknown:
            raise ValueError(f"Shard domains not in configuration: {unknown}")
        domains = [d for d in domains if d in set(map(str, shard["domains"]))]
    if shard.get("models"):
        unknown = sorted(set(map(str, shard["models"])) - set(model_names))
        if unknown:
            raise ValueError(f"Shard models not in configuration: {unknown}")
        model_names = [m for m in model_names if m in set(map(str, shard["models"]))]
    if shard.get("seeds"):
        wanted_seeds = {int(x) for x in shard["seeds"]}
        unknown = sorted(wanted_seeds - set(seeds))
        if unknown:
            raise ValueError(f"Shard seeds not in configuration: {unknown}")
        seeds = [s for s in seeds if s in wanted_seeds]
    alphas = [float(a) for a in exp["risk_budgets"]]
    primary_alpha = float(exp.get("primary_alpha", 0.05 if 0.05 in alphas else alphas[0]))
    primary_metric = str(exp.get("primary_metric", "coverage"))
    primary_comparator = str(exp.get("primary_comparator", "reachable_set_verification_adapted_iclr2024"))
    calibrator_name = str(exp.get("calibrator", "platt"))
    proportions = dict(exp["split_proportions"])
    n_samples = int(exp.get("samples_per_domain", 1000))
    oracle_samples = int(exp.get("oracle_samples", 128))
    robustness_samples = int(exp.get("robustness_samples", 48))
    oracle_threshold = float(exp.get("oracle_success_threshold", 0.8))
    min_accept = int(exp.get("min_gate_accept", 1)); delta = float(exp.get("confidence_delta", 0.05))
    threshold_points = int(exp.get("threshold_grid_points", 5))
    max_instances = exp.get("max_recourse_instances_per_split")
    shift_magnitudes = [float(x) for x in exp.get("shift_magnitudes", [])]
    # v0.4.0 (I2): shifted candidates are labelled with the same Monte Carlo
    # budget as the in-distribution oracle/evidence unless explicitly overridden.
    shift_oracle_samples = int(exp.get("shift_oracle_samples", oracle_samples))
    shift_robustness_samples = int(exp.get("shift_robustness_samples", robustness_samples))
    split_caps = {str(k): int(v) for k, v in dict(exp.get("split_instance_caps", {}) or {}).items()}
    gate_cal_extra_samples = int(exp.get("gate_cal_extra_samples", 0) or 0)
    gate_cal_size_grid = sorted({int(v) for v in (exp.get("gate_cal_size_grid") or [])})
    supervised_baselines = bool(exp.get("supervised_baselines", True))
    reachml_aggregations = [str(a) for a in exp.get("reachml_aggregations", ["mean", "min", "wmean", "noisyor", "product"])]
    revision_unsupervised = bool(exp.get("revision_unsupervised_scores", True))
    primary_domains = [d for d in exp.get("primary_inference_domains", primary_inference_domains()) if d in all_domains]
    if config.profile == "full" and len(primary_domains) < 6:
        raise ValueError("FULL protocol requires at least six independent primary synthetic-SCM domains")
    if not resume or not (store.csv / "protocol_power.csv").exists():
        rows["protocol_power.csv"] = [_minimum_p_record(primary_domains)]

    # Transparent baseline registry; exact external paper code is never silently substituted.
    baseline_status = []
    official_gate_specs={str(item.get("name")):dict(item) for item in exp.get("official_gate_plugins", [])}
    requested_methods=list(exp.get("baseline_methods", []))
    internal_methods=[name for name in requested_methods if name not in official_gate_specs]
    baseline_scorers = default_baseline_scorers(dict(exp.get("baseline_settings", {})), internal_methods or (None if not requested_methods else []))
    for name in requested_methods:
        if name in official_gate_specs:
            baseline_scorers.append(load_official_gate_scorer(official_gate_specs[name]))
    for scorer in baseline_scorers:
        prov=getattr(scorer,"provenance",{})
        is_official=bool(prov)
        if scorer.name == "reachml_responsiveness_official":
            implementation_kind = "official_authors_package_with_candidate_release_mapping"
            # The underlying feature-responsiveness computation is official; the
            # conversion to a candidate-release score is an explicit adaptation.
            exact_external_code = False
        elif is_official:
            implementation_kind = "official_external_adapter"
            exact_external_code = True
        else:
            implementation_kind = "adapted_published_baseline" if getattr(scorer, "publication", None) else "control"
            exact_external_code = False
        baseline_status.append({"name": scorer.name, "role": "gate_baseline", "publication": getattr(scorer, "publication", "control"), "implementation_kind": implementation_kind, "adaptation": getattr(scorer, "adaptation", ""), "exact_external_code": exact_external_code, "repository": prov.get("repository", "") if is_official else "", "revision": prov.get("revision", "") if is_official else "", "package": prov.get("package", "") if is_official else "", "version": prov.get("version", "") if is_official else ""})
    official_specs = {str(item.get("name")): dict(item) for item in exp.get("official_generator_plugins", [])}
    for name in exp.get("generators", []):
        if name in official_specs:
            provenance=dict(official_specs[name].get("provenance", {}))
            baseline_status.append({"name": name, "role": "recourse_generator", "publication": provenance.get("paper", "external paper"), "implementation_kind": "official_external_adapter", "adaptation": "local wrapper around pinned external implementation", "exact_external_code": True, "repository": provenance.get("repository", ""), "revision": provenance.get("revision", "")})
        else:
            if name == "icarma_objective_reproduction_2026":
                baseline_status.append({"name": name, "role": "recourse_generator", "publication": "Budde et al., FAccT 2026", "implementation_kind": "paper_objective_reproduction_not_official_code", "adaptation": "individualized hard actionability + soft preference/cost objective; not the authors' amortized iCARMA implementation", "exact_external_code": False})
            else:
                baseline_status.append({"name": name, "role": "recourse_generator", "publication": "reference family" if name.endswith("_reference") else "internal control", "implementation_kind": "transparent_reference" if name.endswith("_reference") or "causal" in name else "internal", "adaptation": "", "exact_external_code": False})
    if not resume or not (store.csv / "published_baseline_status.csv").exists():
        rows["published_baseline_status.csv"] = baseline_status
    log(logger, "PLAN", f"domains={len(domains)} models={len(model_names)} seeds={len(seeds)} alphas={len(alphas)} generators={len(exp.get('generators', []))} baselines={len(baseline_scorers)} samples_per_domain={n_samples}")
    log(logger, "PLAN_DOMAINS", ",".join(domains))
    log(logger, "PLAN_MODELS", ",".join(model_names))
    log(logger, "PLAN_SEEDS", ",".join(map(str, seeds)))
    log(logger, "PLAN_GENERATORS", ",".join(map(str, exp.get("generators", []))))
    log(logger, "PLAN_BASELINES", ",".join(scorer.name for scorer in baseline_scorers))

    for dataset in domains:
        domain = get_domain(dataset)
        for model_name in model_names:
            for seed in seeds:
                block_key = _resume_block_key(dataset, model_name, seed)
                alpha_keys = [CheckpointKey(dataset, model_name, seed, "saa", alpha) for alpha in alphas]
                checkpointed_alpha_keys = {key.alpha: key for key in alpha_keys if checkpoint_store.is_complete(key)} if resume else {}
                completed_alpha_keys = {}
                if resume:
                    generator_names_expected = [str(name) for name in exp.get("generators", [])]
                    completed_alpha_keys = {
                        alpha: key for alpha, key in checkpointed_alpha_keys.items()
                        if _resume_alpha_artifacts_complete(
                            resume_artifact_index, dataset=dataset, model=model_name, seed=seed,
                            alpha=alpha, generators=generator_names_expected,
                        )
                    }
                    block_artifacts_complete = len(completed_alpha_keys) == len(alphas)
                    runtime_complete = (dataset, model_name, int(seed)) in runtime_blocks
                    if block_artifacts_complete and runtime_complete:
                        if not checkpoint_store.is_complete(block_key):
                            checkpoint_store.mark_complete(block_key, {
                                "migrated_from_alpha_checkpoints": True,
                                "alphas": sorted(float(a) for a in completed_alpha_keys),
                            })
                            reason = "migrated_legacy_complete"
                        else:
                            reason = "block_checkpoint"
                        log(logger, "RESUME_BLOCK", f"skip {dataset}/{model_name}/seed{seed} {reason}")
                        continue
                    # A block-level marker is stale if any checkpoint-critical
                    # alpha artifact or runtime row is missing. Repair wins over
                    # marker presence.
                    checkpoint_store.path_for(block_key).unlink(missing_ok=True)
                    if runtime_complete:
                        _purge_resume_runtime_row(store, dataset=dataset, model=model_name, seed=seed)
                        runtime_blocks.discard((dataset, model_name, int(seed)))
                    block_has_historical_alpha = bool(checkpointed_alpha_keys) or any(
                        _resume_alpha_has_any_artifacts(
                            resume_artifact_index, dataset=dataset, model=model_name, seed=seed, alpha=alpha
                        )
                        for alpha in alphas
                    )
                else:
                    block_has_historical_alpha = False
                block_start = time.time()
                stage_timers: dict[str, float] = {}
                log(logger, "BLOCK_START", f"dataset={dataset} model={model_name} seed={seed}")
                X, y = domain.sample(n_samples, numpy_rng(seed, dataset, "data"))
                log(logger, "DATA", f"dataset={dataset} model={model_name} seed={seed} rows={len(X)} features={X.shape[1] if X.ndim == 2 else 0} positives={int(np.sum(y))} negatives={int(len(y)-np.sum(y))}")
                split = stratified_five_way_split(y, proportions, seed=derived_seed(seed, dataset, "split"))
                log(logger, "SPLIT", f"dataset={dataset} model={model_name} seed={seed} sizes=" + json.dumps({k:int(len(v)) for k,v in split.as_dict().items()}, sort_keys=True))
                split_indices = split.as_dict()
                if gate_cal_extra_samples > 0 and getattr(domain, "domain_family", "") == "synthetic_scm":
                    # Exploratory gate-cal scaling (R3.M2): extra i.i.d. factual
                    # rows from the same SCM are appended *after* the original
                    # gate-cal rows, so smaller caps are exact nested prefixes and
                    # every other split (and the predictor) is unchanged.
                    X_extra, y_extra = domain.sample(gate_cal_extra_samples, numpy_rng(seed, dataset, "gate_cal_extra"))
                    base_rows = X.shape[0]
                    X = np.vstack([X, X_extra]); y = np.concatenate([y, y_extra])
                    split_indices["gate_cal"] = np.concatenate([split_indices["gate_cal"], np.arange(base_rows, base_rows + X_extra.shape[0])])
                    log(logger, "GATE_CAL_EXTRA", f"dataset={dataset} model={model_name} seed={seed} extra_rows={X_extra.shape[0]} gate_cal_pool={len(split_indices['gate_cal'])}")
                # Real-data structural proxies and action bounds are fitted only on
                # predictor-train; synthetic known-SCM domains are unchanged.
                if hasattr(domain, "for_reference_data"):
                    domain = domain.for_reference_data(X[split.predictor_train])
                model = make_model(model_name, seed).fit(X[split.predictor_train], y[split.predictor_train]).attach_runtime(runtime)
                log(logger, "MODEL_FIT", f"dataset={dataset} model={model_name} seed={seed} provider={model.provider_manifest().get('active_provider')} cuda_eligible={model.provider_manifest().get('cuda_eligible')}")
                plausibility = PlausibilityModel(n_neighbors=int(exp.get("plausibility_neighbors", 10))).fit(X[split.predictor_train])
                log(logger, "PLAUSIBILITY_FIT", f"dataset={dataset} model={model_name} seed={seed} neighbors={int(exp.get('plausibility_neighbors', 10))}")
                generators = _generator_factory(exp, domain)
                predicted_ref = model.predict(X[split.predictor_train])
                for generator in generators:
                    generator.fit(X[split.predictor_train], predicted_ref, model, domain.context)
                log(logger, "GENERATORS_FIT", f"dataset={dataset} model={model_name} seed={seed} names=" + ",".join(g.name for g in generators))
                for scorer in baseline_scorers:
                    scorer.fit(X[split.predictor_train], y[split.predictor_train], model, domain.context)
                log(logger, "BASELINES_FIT", f"dataset={dataset} model={model_name} seed={seed} names=" + ",".join(scorer.name for scorer in baseline_scorers))
                split_bundles = {}
                for split_name, indices in split_indices.items():
                    if split_name == "predictor_train":
                        continue
                    split_bundles[split_name] = _candidate_bundle(
                        split_name=split_name, indices=indices, X=X, model=model, generators=generators,
                        domain=domain, plausibility=plausibility, seed=seed, oracle_samples=oracle_samples,
                        oracle_success_threshold=oracle_threshold, robustness_samples=robustness_samples,
                        max_instances=split_caps.get(split_name, max_instances), timers=stage_timers,
                    )
                    log(logger, "CANDIDATES", f"dataset={dataset} model={model_name} seed={seed} split={split_name} counts=" + json.dumps({g:int(len(v['candidates'])) for g,v in split_bundles[split_name].items()}, sort_keys=True))
                generator_names = [g.name for g in generators]
                _persist_candidate_records(dataset, domain, model_name, seed, split_bundles, rows["candidate_recourses.csv"], rows["actionability_evidence.csv"], rows["actionability_labels.csv"])
                # Under the pre-patch writer, every completed alpha was persisted
                # only after the block's alpha-independent candidate/evidence/label
                # rows had been atomically written. If at least one alpha already
                # exists, those base rows are historical data and must not be
                # appended again during repair of a partially completed block.
                block_level_files = ("candidate_recourses.csv", "actionability_evidence.csv", "actionability_labels.csv", "candidate_scores.csv", "reachml_responsiveness.csv")
                evidence_nested = {s: {g: split_bundles[s][g]["evidence"] for g in generator_names} for s in split_bundles}
                actionable_nested = {s: {g: split_bundles[s][g]["actionable"] for g in generator_names} for s in split_bundles}
                subgroup_median = float(np.median(X[split.predictor_train, 0]))

                # The assurance score is a property of the candidate/context, not
                # of the requested deployment risk budget. Fit/calibrate it once
                # per dataset-model-seed block; alpha changes only the certified
                # selective-release policy downstream.
                t_fit = time.perf_counter()
                risk_model, calibrator, columns, calibration_metrics = _fit_risk_and_calibrator(
                    split_bundles, seed=derived_seed(seed, dataset, model_name, "risk"),
                    calibrator_name=calibrator_name,
                )
                stage_timers["seconds_risk_fit"] = time.perf_counter() - t_fit
                log(logger, "ASSURANCE_FIT", f"dataset={dataset} model={model_name} seed={seed} calibrator={calibrator_name} evidence_columns={len(columns)} brier={calibration_metrics['risk_cal_brier']:.8g} ece={calibration_metrics['risk_cal_ece']:.8g}")

                # Alpha-independent scientific objects are computed once per
                # dataset-model-seed block.  This is both a performance guard and
                # a semantic guard: changing the deployment risk budget must not
                # regenerate candidates, refit evidence models, or resample a
                # published baseline score.
                variants = _ablation_variants()
                ablation_models: dict[str, tuple[Any, Any, np.ndarray]] = {}
                for variant, keep in variants:
                    rm, cal, cols, _ = _fit_risk_and_calibrator(
                        split_bundles,
                        seed=derived_seed(seed, dataset, model_name, "ablation", variant),
                        calibrator_name=calibrator_name,
                        columns=keep,
                    )
                    ablation_models[variant] = (rm, cal, cols)
                log(logger, "ABLATIONS_READY", f"dataset={dataset} model={model_name} seed={seed} variants={len(ablation_models)}")

                t_base = time.perf_counter()
                baseline_score_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {g: {} for g in generator_names}
                reachml_raw: dict[str, dict[str, np.ndarray]] = {g: {} for g in generator_names}
                for generator_name in generator_names:
                    for scorer in baseline_scorers:
                        split_scores: dict[str, np.ndarray] = {}
                        # assurance_train is scored last (v0.4.0, needed by the
                        # supervised comparators); every split has its own RNG
                        # stream, so the v0.3.4 risk_cal/gate_cal/test scores
                        # are reproduced exactly.
                        for split_name in ("risk_cal", "gate_cal", "test", "assurance_train"):
                            candidates = split_bundles[split_name][generator_name]["candidates"]
                            score_rng = numpy_rng(seed, dataset, model_name, generator_name, scorer.name, split_name)
                            if hasattr(scorer, "score_with_details"):
                                split_scores[split_name], raw = scorer.score_with_details(
                                    candidates, model=model, context=domain.context, rng=score_rng,
                                )
                                reachml_raw[generator_name][split_name] = raw
                            else:
                                split_scores[split_name] = scorer.score(
                                    candidates, model=model, context=domain.context, rng=score_rng,
                                )
                        baseline_score_cache[generator_name][scorer.name] = split_scores
                stage_timers["seconds_baselines"] = time.perf_counter() - t_base
                t_rev = time.perf_counter()
                log(logger, "BASELINE_SCORES_READY", f"dataset={dataset} model={model_name} seed={seed} generator_count={len(generator_names)} baseline_count={len(baseline_scorers)}")

                # v0.4.0 revision comparators (R1.5, R1.6, R1.7, R3.M1, R3.M3).
                comparator_names = [scorer.name for scorer in baseline_scorers]
                derived_names, supervised_specs = _revision_method_plan(
                    comparator_names=comparator_names, has_reachml=any(reachml_raw[g] for g in generator_names),
                    reachml_aggregations=reachml_aggregations, unsupervised=revision_unsupervised,
                    supervised=supervised_baselines,
                )
                revision_scores = _revision_scores(
                    split_bundles=split_bundles, generator_names=generator_names,
                    baseline_score_cache=baseline_score_cache, reachml_raw=reachml_raw,
                    derived_names=derived_names, supervised_specs=supervised_specs,
                    comparator_names=comparator_names, seed=seed, dataset=dataset, model_name=model_name,
                    calibrator_name=calibrator_name,
                )
                _persist_revision_records(
                    dataset=dataset, domain=domain, model_name=model_name, seed=seed,
                    split_bundles=split_bundles, generator_names=generator_names,
                    risk_model=risk_model, calibrator=calibrator, columns=columns,
                    baseline_score_cache=baseline_score_cache, revision_scores=revision_scores,
                    reachml_raw=reachml_raw, score_rows=rows["candidate_scores.csv"],
                    reachml_rows=rows["reachml_responsiveness.csv"],
                )
                if resume and block_has_historical_alpha:
                    for base_filename in block_level_files:
                        rows[base_filename].clear()
                stage_timers["seconds_revision_methods"] = time.perf_counter() - t_rev
                t_shift = time.perf_counter()
                log(logger, "REVISION_SCORES_READY", f"dataset={dataset} model={model_name} seed={seed} derived={len(derived_names)} supervised={len(supervised_specs)}")

                shifted_bundles: dict[float, dict[str, dict[str, Any]]] = {}
                shifted_baseline_scores: dict[float, dict[str, dict[str, np.ndarray]]] = {}
                for magnitude in shift_magnitudes:
                    if domain.domain_family == "real_distribution_stress":
                        Xs = domain.shift_existing(X[split.test], magnitude)
                    else:
                        Xs, _ = domain.sample(
                            max(100, int(n_samples * 0.25)),
                            numpy_rng(seed, dataset, "shift", magnitude),
                            shift=magnitude,
                        )
                    shifted = _candidate_bundle(
                        split_name=f"shift_{magnitude:g}", indices=np.arange(Xs.shape[0]), X=Xs,
                        model=model, generators=generators, domain=domain, plausibility=plausibility,
                        seed=derived_seed(seed, magnitude, "shift"),
                        oracle_samples=shift_oracle_samples,
                        oracle_success_threshold=oracle_threshold,
                        robustness_samples=shift_robustness_samples,
                        max_instances=max_instances,
                    )
                    shifted_bundles[magnitude] = shifted
                    shifted_baseline_scores[magnitude] = {g: {} for g in generator_names}
                    for generator_name in generator_names:
                        candidates = shifted[generator_name]["candidates"]
                        for scorer in baseline_scorers:
                            shifted_baseline_scores[magnitude][generator_name][scorer.name] = scorer.score(
                                candidates, model=model, context=domain.context,
                                rng=numpy_rng(seed, dataset, model_name, generator_name, scorer.name, "shift", magnitude),
                            )
                    log(logger, "SHIFT_READY", f"dataset={dataset} model={model_name} seed={seed} magnitude={magnitude} counts=" + json.dumps({g:int(len(v['candidates'])) for g,v in shifted.items()}, sort_keys=True))

                stage_timers["seconds_shift"] = time.perf_counter() - t_shift
                for alpha in alphas:
                    log(logger, "ALPHA_START", f"dataset={dataset} model={model_name} seed={seed} alpha={alpha}")
                    key = CheckpointKey(dataset, model_name, seed, "saa", alpha)
                    if resume:
                        artifact_complete = _resume_alpha_artifacts_complete(
                            resume_artifact_index, dataset=dataset, model=model_name, seed=seed,
                            alpha=alpha, generators=generator_names,
                        )
                        checkpoint_complete = checkpoint_store.is_complete(key)
                        if checkpoint_complete and artifact_complete:
                            log(logger, "RESUME", f"skip {key.slug()}")
                            continue
                        has_partial = checkpoint_complete or _resume_alpha_has_any_artifacts(
                            resume_artifact_index, dataset=dataset, model=model_name, seed=seed, alpha=alpha
                        )
                        if has_partial:
                            log(logger, "RESUME_REPAIR", f"purge and recompute incomplete alpha artifacts: {key.slug()}")
                            _purge_resume_alpha_rows(store, dataset=dataset, model=model_name, seed=seed, alpha=alpha)
                            checkpoint_store.path_for(key).unlink(missing_ok=True)
                            _drop_resume_alpha_from_index(
                                resume_artifact_index, dataset=dataset, model=model_name, seed=seed, alpha=alpha
                            )
                    selected_certs: dict[str, GateCertificate] = {}
                    selected_baseline_certs: dict[str, dict[str, GateCertificate]] = {g: {} for g in generator_names}
                    for generator_name in generator_names:
                        cert, _ = _generator_certificate(
                            generator_name=generator_name, split_bundles=split_bundles, risk_model=risk_model,
                            calibrator=calibrator, columns=columns,
                            alpha=alpha, delta=delta, min_accept=min_accept, threshold_points=threshold_points,
                        )
                        selected_certs[generator_name] = cert
                        cert_base = {"dataset": dataset, "domain_family": domain.domain_family, "oracle_kind": domain.oracle_kind, "model": model_name, "seed": seed, "generator": generator_name}
                        rows["certification_results.csv"].extend(_cert_rows(cert_base, "SAA", cert))

                        content = split_bundles["test"][generator_name]; X_test = content["evidence"]; y_test = content["actionable"]
                        scores = calibrator.transform(risk_model.predict_failure_probability(X_test[:, columns]))
                        release = release_mask(scores, cert)
                        common = {"dataset": dataset, "domain_family": domain.domain_family, "oracle_kind": domain.oracle_kind, "analysis_scope": "primary" if dataset in primary_domains else "real_distribution_stress", "model": model_name, "seed": seed, "alpha": alpha, "generator": generator_name}
                        for i, candidate in enumerate(content["candidates"]):
                            rows["risk_predictions.csv"].append({**common, "instance_id": candidate.instance_id, "risk_score": float(scores[i]), **calibration_metrics})
                            rows["gate_decisions.csv"].append({**common, "instance_id": candidate.instance_id, "method": "SAA", "release": bool(release[i]), "actionable": bool(y_test[i]), "certificate_scope": "generator_specific_gate_cal"})
                        cov, risk = risk_coverage_curve(scores, y_test)
                        for c, r in zip(cov, risk):
                            rows["risk_coverage.csv"].append({**common, "method": "SAA", "coverage": float(c), "risk": float(r)})
                        rows["baseline_results.csv"].append(_method_row(common, "SAA", y_test, scores, release, cert, alpha))
                        no_release = np.ones(y_test.shape, dtype=bool)
                        rows["baseline_results.csv"].append(_method_row(common, "no_gate", y_test, None, no_release, None, alpha))
                        # Diagnostic control with exactly the same test coverage as SAA.
                        matched = np.zeros(y_test.shape, dtype=bool)
                        if int(release.sum()):
                            rr = numpy_rng(seed, dataset, model_name, generator_name, alpha, "matched_random")
                            matched[rr.choice(y_test.size, size=int(release.sum()), replace=False)] = True
                        rows["baseline_results.csv"].append(_method_row(common, "random_matched_coverage_diagnostic", y_test, None, matched, None, alpha))
                        _evaluate_subgroups(base=common, method="SAA", candidates=content["candidates"], y=y_test, release=release, median=subgroup_median, rows=rows["subgroup_results.csv"])
                        _evaluate_subgroups(base=common, method="no_gate", candidates=content["candidates"], y=y_test, release=no_release, median=subgroup_median, rows=rows["subgroup_results.csv"])

                        # Same generator, same candidate sets, same gate-cal size and same risk-control rule.
                        for scorer in baseline_scorers:
                            cached_scores = baseline_score_cache[generator_name][scorer.name]
                            rc_score = cached_scores["risk_cal"]
                            thresholds_b = fixed_threshold_grid(rc_score, points=min(threshold_points, max(2, rc_score.size)))
                            gc_score = cached_scores["gate_cal"]
                            gc_failure = (~split_bundles["gate_cal"][generator_name]["actionable"]).astype(int)
                            cert_b = certify_thresholds(gc_score, gc_failure, thresholds_b, alpha=alpha, delta=delta, min_accept=min_accept)
                            selected_baseline_certs[generator_name][scorer.name] = cert_b
                            rows["certification_results.csv"].extend(_cert_rows(cert_base, scorer.name, cert_b))
                            test_score = cached_scores["test"]
                            release_b = release_mask(test_score, cert_b)
                            rows["baseline_results.csv"].append(_method_row(common, scorer.name, y_test, test_score, release_b, cert_b, alpha))
                            bcov, brisk = risk_coverage_curve(test_score, y_test)
                            for c_value, r_value in zip(bcov, brisk):
                                rows["risk_coverage.csv"].append({**common, "method": scorer.name, "coverage": float(c_value), "risk": float(r_value)})
                            _evaluate_subgroups(base=common, method=scorer.name, candidates=content["candidates"], y=y_test, release=release_b, median=subgroup_median, rows=rows["subgroup_results.csv"])
                            for i, candidate in enumerate(content["candidates"]):
                                rows["gate_decisions.csv"].append({**common, "instance_id": candidate.instance_id, "method": scorer.name, "release": bool(release_b[i]), "actionable": bool(y_test[i]), "certificate_scope": "generator_specific_gate_cal"})

                        # v0.4.0 revision comparators: derived unsupervised scores
                        # (ReachML aggregations, overlap rule, signal mean) and
                        # supervised comparators, all certified by the identical
                        # generator-specific risk-cal/gate-cal rule.
                        gc_failure_g = (~split_bundles["gate_cal"][generator_name]["actionable"]).astype(int)
                        for method_name, per_generator in revision_scores.items():
                            sc = per_generator[generator_name]
                            if sc["risk_cal"].size == 0:
                                continue
                            _thr_r, cert_r = _certify_scores(sc["risk_cal"], sc["gate_cal"], gc_failure_g, alpha=alpha, delta=delta, min_accept=min_accept, threshold_points=threshold_points)
                            rows["certification_results.csv"].extend(_cert_rows(cert_base, method_name, cert_r))
                            release_r = release_mask(sc["test"], cert_r)
                            rows["baseline_results.csv"].append(_method_row(common, method_name, y_test, sc["test"], release_r, cert_r, alpha))

                        if gate_cal_size_grid:
                            saa_scores_g = {sp: calibrator.transform(risk_model.predict_failure_probability(split_bundles[sp][generator_name]["evidence"][:, columns])) if len(split_bundles[sp][generator_name]["actionable"]) else np.empty(0) for sp in ("risk_cal", "gate_cal", "test")}
                            scaling_methods: dict[str, dict[str, np.ndarray]] = {"SAA": saa_scores_g}
                            for scorer in baseline_scorers:
                                scaling_methods[scorer.name] = baseline_score_cache[generator_name][scorer.name]
                            for method_name, per_generator in revision_scores.items():
                                scaling_methods[method_name] = per_generator[generator_name]
                            for method_name, sc in scaling_methods.items():
                                if sc["risk_cal"].size == 0:
                                    continue
                                for cap in gate_cal_size_grid:
                                    n_gc = min(int(cap), int(sc["gate_cal"].size))
                                    _thr_s, cert_s = _certify_scores(sc["risk_cal"], sc["gate_cal"][:n_gc], gc_failure_g[:n_gc], alpha=alpha, delta=delta, min_accept=min_accept, threshold_points=threshold_points)
                                    met_s = selective_metrics(y_test, release_mask(sc["test"], cert_s))
                                    rows["gatecal_scaling_results.csv"].append({**common, "method": method_name, "gate_cal_cap": int(cap), "gate_cal_n": n_gc, "gate_cal_accepted": cert_s.accepted, "threshold": cert_s.threshold if cert_s.threshold is not None else float("nan"), "certified_upper_bound": cert_s.upper_risk_bound, "coverage": met_s.actionability_coverage, "useful_coverage": met_s.useful_recourse_coverage, "narr": met_s.non_actionable_recommendation_rate, "threshold_family_size": len(cert_s.certificates)})

                    # Full and leave-one-evidence-out ablations use risk models
                    # fitted once before the alpha loop.  Only certification varies
                    # with alpha.
                    for variant, _keep in variants:
                        rm, cal, cols = ablation_models[variant]
                        for generator_name in generator_names:
                            cert_a, _ = _generator_certificate(generator_name=generator_name, split_bundles=split_bundles, risk_model=rm, calibrator=cal, columns=cols, alpha=alpha, delta=delta, min_accept=min_accept, threshold_points=threshold_points)
                            test = split_bundles["test"][generator_name]; score = cal.transform(rm.predict_failure_probability(test["evidence"][:, cols])); rel = release_mask(score, cert_a); metric = selective_metrics(test["actionable"], rel)
                            rows["ablation_results.csv"].append({"dataset": dataset, "domain_family": domain.domain_family, "model": model_name, "seed": seed, "alpha": alpha, "generator": generator_name, "ablation": variant, "narr": metric.non_actionable_recommendation_rate, "coverage": metric.actionability_coverage, "useful_coverage": metric.useful_recourse_coverage, "certified_upper_bound": cert_a.upper_risk_bound, "aurc": actionability_aurc(score, test["actionable"]) if len(score) else float("nan"), "threshold": cert_a.threshold if cert_a.threshold is not None else float("nan"), "gate_cal_accepted": cert_a.accepted})

                    if bool(exp.get("cross_generator", True)) and len(generator_names) >= 2:
                        for result in leave_one_generator_out(evidence=evidence_nested, actionable=actionable_nested, alpha=alpha, delta=delta, seed=derived_seed(seed, dataset, model_name, "cross_generator"), calibrator_name=calibrator_name, min_accept=min_accept, threshold_points=threshold_points):
                            rows["cross_generator_results.csv"].append({"dataset": dataset, "domain_family": domain.domain_family, "model": model_name, "seed": seed, **asdict(result)})

                    # Shift candidates and baseline scores are generated once
                    # before the alpha loop.  The in-distribution certificate is
                    # then applied as stress evidence without a transfer claim.
                    for magnitude in shift_magnitudes:
                        shifted = shifted_bundles[magnitude]
                        for generator_name in generator_names:
                            content = shifted[generator_name]
                            if not len(content["actionable"]):
                                continue
                            score = calibrator.transform(risk_model.predict_failure_probability(content["evidence"][:, columns]))
                            rel = release_mask(score, selected_certs[generator_name])
                            met = selective_metrics(content["actionable"], rel)
                            rows["shift_results.csv"].append({"dataset": dataset, "domain_family": domain.domain_family, "model": model_name, "seed": seed, "alpha": alpha, "generator": generator_name, "method": "SAA", "shift_magnitude": magnitude, "narr": met.non_actionable_recommendation_rate, "coverage": met.actionability_coverage, "useful_coverage": met.useful_recourse_coverage, "certificate_transfer": "not_guaranteed_under_shift", "id_certificate_upper_bound": selected_certs[generator_name].upper_risk_bound})
                            for scorer in baseline_scorers:
                                cert_shift = selected_baseline_certs[generator_name].get(scorer.name)
                                if cert_shift is None:
                                    continue
                                shifted_score = shifted_baseline_scores[magnitude][generator_name][scorer.name]
                                shifted_release = release_mask(shifted_score, cert_shift)
                                shifted_metrics = selective_metrics(content["actionable"], shifted_release)
                                rows["shift_results.csv"].append({"dataset": dataset, "domain_family": domain.domain_family, "model": model_name, "seed": seed, "alpha": alpha, "generator": generator_name, "method": scorer.name, "shift_magnitude": magnitude, "narr": shifted_metrics.non_actionable_recommendation_rate, "coverage": shifted_metrics.actionability_coverage, "useful_coverage": shifted_metrics.useful_recourse_coverage, "certificate_transfer": "not_guaranteed_under_shift", "id_certificate_upper_bound": cert_shift.upper_risk_bound})

                    checkpoint_payload = {"certificates": {g: asdict(c) for g, c in selected_certs.items()}}
                    _resume_append_and_checkpoint(
                        store=store, checkpoint_store=checkpoint_store, rows=rows, filenames=filenames,
                        key=key, checkpoint_payload=checkpoint_payload,
                    )
                    if resume:
                        _register_resume_alpha_in_index(
                            resume_artifact_index, dataset=dataset, model=model_name, seed=seed,
                            alpha=alpha, generators=generator_names,
                        )
                    log(logger, "ALPHA_DONE", f"dataset={dataset} model={model_name} seed={seed} alpha={alpha} checkpoint={key.slug()}")
                block_seconds = time.time() - block_start
                provider_manifest = model.provider_manifest()
                rows["runtime_metrics.csv"].append({"dataset": dataset, "domain_family": domain.domain_family, "model": model_name, "seed": seed, "seconds": block_seconds, "backend": runtime.backend, "device": runtime.device_name, "runtime_scope": "hybrid_gpu_first", **provider_manifest, **{k: float(v) for k, v in sorted(stage_timers.items())}})
                _resume_append_and_checkpoint(
                    store=store, checkpoint_store=checkpoint_store, rows=rows, filenames=filenames,
                    key=block_key,
                    checkpoint_payload={"alphas": [float(a) for a in alphas], "runtime_persisted": True},
                )
                runtime_blocks.add((dataset, model_name, int(seed)))
                if int(provider_manifest.get("fallback_count", 0) or 0) > 0:
                    log(logger, "FALLBACK", f"dataset={dataset} model={model_name} seed={seed} count={provider_manifest.get('fallback_count')} last={provider_manifest.get('last_fallback_reason')} reasons={provider_manifest.get('fallback_reasons')}")
                log(logger, "BLOCK_DONE", f"dataset={dataset} model={model_name} seed={seed} seconds={block_seconds:.3f} provider={provider_manifest.get('active_provider')} fallback_count={provider_manifest.get('fallback_count')}")

    # All units were committed through the append journal (fresh and resume).
    # Never rewrite historical multi-GB CSVs from memory; only materialise
    # header-only files for result families that produced no rows.
    if any(rows[filename] for filename in filenames):
        # Rows emitted outside an alpha/block commit (e.g. provenance tables
        # when no block was executed) are committed here.
        _resume_append_and_checkpoint(
            store=store, checkpoint_store=checkpoint_store, rows=rows, filenames=filenames,
            key=CheckpointKey("__run__", "__final__", 0, "__final__", -1.0),
            checkpoint_payload={"final_flush": True},
        )
    for filename in filenames:
        path = store.csv / filename
        if not path.exists() or path.stat().st_size == 0:
            store.write_frame(filename, _frame_from_records(filename, []))
    baseline_path = store.csv / "baseline_results.csv"
    try:
        baseline_frame = pd.read_csv(baseline_path) if baseline_path.exists() else _frame_from_records("baseline_results.csv", [])
    except pd.errors.EmptyDataError:
        baseline_frame = _frame_from_records("baseline_results.csv", [])

    statistical_frame, posthoc_frame = compute_run_statistics(
        baseline_frame, primary_alpha=primary_alpha, primary_metric=primary_metric,
        primary_comparator=primary_comparator, original_methods=[scorer.name for scorer in baseline_scorers],
    )
    store.write_frame("statistical_tests.csv", statistical_frame)
    store.write_frame("statistical_tests_posthoc.csv", posthoc_frame)
    log(logger, "STATISTICS", f"rows={len(statistical_frame)} posthoc_rows={len(posthoc_frame)}")

    manifest = {
        "project": "Selective Actionability Assurance", "version": PACKAGE_VERSION, "profile": config.profile,
        "shard": {k: list(v) for k, v in shard.items()} if shard else None,
        "shift_oracle_samples": shift_oracle_samples, "shift_robustness_samples": shift_robustness_samples,
        "config": str(config.path), "scientific_fingerprint": fingerprint, "runtime": runtime.manifest(), "elapsed_seconds": time.time() - start,
        "scientific_separation": "No mathematical/scientific code reused from Dependable XAI v0.4.7; engineering lessons only.",
        "certification_unit": "original_instance_within_generator",
        "certificate_scope": "generator_specific_gate_cal",
        "primary_inference_domains": primary_domains,
        "primary_alpha": primary_alpha,
        "primary_metric": primary_metric,
        "primary_comparator": primary_comparator,
        "real_distribution_stress_domains": [d for d in all_domains if d not in primary_domains],
        "shift_guarantee": "ID certificate is evaluated under shift as stress evidence; no finite-sample transfer guarantee is claimed.",
        "runtime_scope": "GPU-first hybrid; GPU is used only by compatible computational providers and CPU fallback is explicit.",
        "outputs": sorted(filenames) + ["statistical_tests.csv", "statistical_tests_posthoc.csv"],
    }
    store.write_manifest("run_manifest.json", manifest)
    log(logger, "REPORT_START", f"output_root={output_root}")
    generated_reports = generate_reports(output_root)
    log(logger, "REPORT_DONE", "files=" + ",".join(str(path.relative_to(output_root)) for path in generated_reports))
    manifest["generated_reports"] = [str(path.relative_to(output_root)) for path in generated_reports]
    store.write_manifest("run_manifest.json", manifest)
    log(logger, "DONE", f"completed in {manifest['elapsed_seconds']:.2f}s")
    if not hard_exit:
        from .logging_utils import close_logger
        close_logger(logger)
    if hard_exit:
        # CLI-only deterministic termination. All artifacts and reports are already
        # atomically persisted at this point. Avoid third-party native-object
        # finalizers that can hang during interpreter shutdown after a completed run.
        import os, sys
        for handler in list(getattr(logger, "handlers", [])):
            try: handler.flush()
            except Exception: pass
        try: sys.stdout.flush(); sys.stderr.flush()
        finally: os._exit(0)
    return manifest
