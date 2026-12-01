from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import copy
import hashlib
import json
import yaml


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    path: Path

    @property
    def profile(self) -> str:
        return str(self.raw.get("profile", "demo"))

    @property
    def output_root(self) -> Path:
        return Path(self.raw.get("output", {}).get("root", "results"))

    @property
    def experiment(self) -> dict[str, Any]:
        return dict(self.raw["experiment"])

    @property
    def compute(self) -> dict[str, Any]:
        return dict(self.raw.get("compute", {}))

    @property
    def scientific_fingerprint(self) -> str:
        """Stable hash of all scientific/runtime settings except output location."""
        payload=copy.deepcopy(self.raw)
        payload.pop("output",None)
        encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def load_config(path: str | Path) -> Config:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    _validate_config(raw)
    return Config(raw=raw, path=config_path)


def _validate_config(raw: dict[str, Any]) -> None:
    if "experiment" not in raw:
        raise ValueError("Missing experiment section")
    exp = raw["experiment"]
    seeds = list(exp.get("seeds", []))
    if not seeds:
        raise ValueError("At least one seed is required")
    try:
        normalized_seeds=[int(value) for value in seeds]
    except Exception as error:
        raise ValueError("All seeds must be integers") from error
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("Seeds must be unique")
    alphas = [float(value) for value in exp.get("risk_budgets", [])]
    if not alphas:
        raise ValueError("At least one risk budget is required")
    if len(set(alphas)) != len(alphas):
        raise ValueError("Risk budgets must be unique")
    if any(not 0.0 < value < 1.0 for value in alphas):
        raise ValueError("Risk budgets must lie in (0, 1)")
    delta = float(exp.get("confidence_delta", 0.05))
    if not 0.0 < delta < 1.0:
        raise ValueError("confidence_delta must lie in (0, 1)")
    proportions = dict(exp.get("split_proportions", {}))
    required = ["predictor_train", "assurance_train", "risk_cal", "gate_cal", "test"]
    if set(required) - set(proportions):
        raise ValueError(f"split_proportions must contain: {required}")
    total = sum(float(proportions[name]) for name in required)
    if abs(total - 1.0) > 1e-9:
        raise ValueError("split_proportions must sum to 1")
    if any(float(proportions[name]) <= 0 for name in required):
        raise ValueError("All split proportions must be positive")
    if int(exp.get("oracle_samples", 0)) < 10:
        raise ValueError("oracle_samples must be at least 10")
    threshold = float(exp.get("oracle_success_threshold", 0.8))
    if not 0.0 < threshold <= 1.0:
        raise ValueError("oracle_success_threshold must lie in (0, 1]")
    min_accept = int(exp.get("min_gate_accept", 1))
    if min_accept < 1:
        raise ValueError("min_gate_accept must be >=1")
    if int(exp.get("samples_per_domain", 0)) < 50:
        raise ValueError("samples_per_domain must be at least 50")
    if int(exp.get("robustness_samples", 0)) < 1:
        raise ValueError("robustness_samples must be positive")
    if int(exp.get("plausibility_neighbors", 0)) < 1:
        raise ValueError("plausibility_neighbors must be positive")
    max_instances=exp.get("max_recourse_instances_per_split")
    if max_instances is not None and int(max_instances) < 1:
        raise ValueError("max_recourse_instances_per_split must be null or positive")
    shifts=[float(value) for value in exp.get("shift_magnitudes", [])]
    if any(value < 0 for value in shifts):
        raise ValueError("shift_magnitudes must be nonnegative")
    models=[str(value) for value in exp.get("models", [])]
    if not models:
        raise ValueError("At least one predictive model is required")
    known_models={"logistic","lr","random_forest","rf","hist_gb","hgb"}
    unknown_models=sorted(set(models)-known_models)
    if unknown_models:
        raise ValueError(f"Unknown predictive models: {unknown_models}")
    domains=[str(value) for value in exp.get("domains", [])]
    if not domains or len(set(domains)) != len(domains):
        raise ValueError("domains must be a non-empty list without duplicates")
    from .domains import available_domains
    unknown_domains=sorted(set(domains)-set(available_domains()))
    if unknown_domains:
        raise ValueError(f"Unknown domains: {unknown_domains}")
    generators=[str(value) for value in exp.get("generators", [])]
    if not generators or len(set(generators)) != len(generators):
        raise ValueError("generators must be a non-empty list without duplicates")
    official=[dict(value) for value in exp.get("official_generator_plugins", [])]
    official_names=[str(value.get("name", "")) for value in official]
    if any(not name for name in official_names) or len(set(official_names)) != len(official_names):
        raise ValueError("official_generator_plugins require unique non-empty names")
    for item in official:
        if not str(item.get("generate", "")).strip() or ":" not in str(item.get("generate", "")):
            raise ValueError("official_generator_plugins require generate=module:function")
        provenance=dict(item.get("provenance", {}))
        for field in ("paper","repository","revision"):
            if not str(provenance.get(field, "")).strip():
                raise ValueError(f"official generator provenance requires {field}")
        revision=str(provenance["revision"]).strip()
        if revision.lower() in {"main","master","head","latest","current"} or len(revision) < 7:
            raise ValueError("official generator revision must be an immutable commit/tag identifier")
    known_generators={"random_search","nearest_positive","coordinate","face_reference","care_reference","individualized_causal_oracle","causal_moea_reference","icarma_objective_reproduction_2026"}|set(official_names)
    unknown_generators=sorted(set(generators)-known_generators)
    if unknown_generators:
        raise ValueError(f"Unknown recourse generators: {unknown_generators}")
    official_gates=[dict(value) for value in exp.get("official_gate_plugins", [])]
    official_gate_names=[str(value.get("name", "")).strip() for value in official_gates]
    if any(not name for name in official_gate_names) or len(set(official_gate_names)) != len(official_gate_names):
        raise ValueError("official_gate_plugins require unique non-empty names")
    for item in official_gates:
        if not str(item.get("score", "")).strip() or ":" not in str(item.get("score", "")):
            raise ValueError("official_gate_plugins require score=module:function")
        provenance=dict(item.get("provenance", {}))
        for field in ("paper","repository","revision"):
            if not str(provenance.get(field, "")).strip():
                raise ValueError(f"official gate provenance requires {field}")
        revision=str(provenance["revision"]).strip()
        if revision.lower() in {"main","master","head","latest","current"} or len(revision) < 7:
            raise ValueError("official gate revision must be an immutable commit/tag identifier")
    known_baselines={"cost","distance","predictive_uncertainty","candidate_verification_control","reachable_set_verification_adapted_iclr2024","feature_responsiveness_adapted_iclr2025","reachml_responsiveness_official","execution_robustness_control","random"}|set(official_gate_names)
    baseline_methods=[str(value) for value in exp.get("baseline_methods", [])]
    unknown_baselines=sorted(set(baseline_methods)-known_baselines)
    if unknown_baselines:
        raise ValueError(f"Unknown baseline methods: {unknown_baselines}")
    calibrator=str(exp.get("calibrator", "platt"))
    if calibrator not in {"platt","isotonic","identity"}:
        raise ValueError("calibrator must be platt, isotonic, or identity")
    primary_metric=str(exp.get("primary_metric", "coverage"))
    if primary_metric not in {"coverage","useful_coverage","narr","aurc"}:
        raise ValueError("primary_metric is unsupported")
    primary_comparator=str(exp.get("primary_comparator", ""))
    generator_settings=dict(exp.get("generator_settings", {}))
    for key,value in generator_settings.items():
        if key.endswith(("candidates","steps","neighbors","population","generations")) and int(value) < 1:
            raise ValueError(f"generator setting {key} must be positive")
        if key.endswith("scale") and float(value) <= 0:
            raise ValueError(f"generator setting {key} must be positive")
    baseline_settings=dict(exp.get("baseline_settings", {}))
    for key,value in baseline_settings.items():
        if int(value) < 1:
            raise ValueError(f"baseline setting {key} must be positive")

    # v0.4.0 revision settings.
    caps=dict(exp.get("split_instance_caps", {}) or {})
    unknown_caps=sorted(set(map(str,caps))-{"assurance_train","risk_cal","gate_cal","test"})
    if unknown_caps:
        raise ValueError(f"split_instance_caps has unknown splits: {unknown_caps}")
    if any(int(v) < 1 for v in caps.values()):
        raise ValueError("split_instance_caps values must be positive")
    if int(exp.get("gate_cal_extra_samples", 0) or 0) < 0:
        raise ValueError("gate_cal_extra_samples must be nonnegative")
    grid=[int(v) for v in (exp.get("gate_cal_size_grid") or [])]
    if any(v < 1 for v in grid):
        raise ValueError("gate_cal_size_grid values must be positive")
    for key in ("shift_oracle_samples","shift_robustness_samples"):
        if key in exp and int(exp[key]) < 1:
            raise ValueError(f"{key} must be positive")
    from .baselines import REACHML_AGGREGATIONS
    aggs=[str(v) for v in exp.get("reachml_aggregations", [])]
    if set(aggs)-set(REACHML_AGGREGATIONS):
        raise ValueError(f"reachml_aggregations must be a subset of {list(REACHML_AGGREGATIONS)}")

    threshold_points=int(exp.get("threshold_grid_points", 5))
    if threshold_points < 2 or threshold_points > 31:
        raise ValueError("threshold_grid_points must lie in [2,31]")

    if str(raw.get("profile", "demo")) == "full":
        if primary_comparator and primary_comparator not in baseline_methods:
            raise ValueError("primary_comparator must be listed in baseline_methods")
        domains = list(exp.get("domains", []))
        primary = list(exp.get("primary_inference_domains", []))
        if len(primary) < 6:
            raise ValueError("full profile requires at least six primary_inference_domains")
        if not set(primary).issubset(set(domains)):
            raise ValueError("primary_inference_domains must be included in domains")
        if not any(str(name).endswith("_real") for name in domains):
            raise ValueError("full profile requires at least one empirical real-distribution stress domain")
        if not list(exp.get("shift_magnitudes", [])):
            raise ValueError("full profile requires shift_magnitudes")
        primary_alpha = float(exp.get("primary_alpha", -1))
        if primary_alpha not in alphas:
            raise ValueError("primary_alpha must be one of risk_budgets")
        if exp.get("max_recourse_instances_per_split") is None:
            raise ValueError("full profile requires bounded max_recourse_instances_per_split")
        if bool(exp.get("publication_protocol", False)):
            if len(normalized_seeds) != 30:
                raise ValueError("publication FULL requires exactly 30 unique seeds")
            required_baseline="reachml_responsiveness_official"
            if required_baseline not in baseline_methods:
                raise ValueError("publication FULL requires reachml_responsiveness_official")
            if "icarma_objective_reproduction_2026" not in generators:
                raise ValueError("publication FULL requires the labeled iCARMA-2026 objective reproduction")
            if primary_comparator != required_baseline:
                raise ValueError("publication FULL primary_comparator must be reachml_responsiveness_official")
            for field in ("publication_requirements","dependency_lock","primary_domain_manifest"):
                value=str(exp.get(field, "")).strip()
                if not value or "PIN_" in value or "your_" in value:
                    raise ValueError(f"publication FULL requires concrete {field}")
            from .protocol import validate_protocol_budget
            validate_protocol_budget(exp)
    compute = dict(raw.get("compute", {}))
    backend = str(compute.get("backend", "auto")).lower()
    if backend not in {"auto", "cpu", "cuda"}:
        raise ValueError("compute.backend must be one of: auto, cpu, cuda")
    min_batch=int(compute.get("min_batch_size",128)); max_batch=int(compute.get("max_batch_size",8192))
    if min_batch < 1 or max_batch < min_batch:
        raise ValueError("compute batch sizes must satisfy 1 <= min_batch_size <= max_batch_size")
    if str(compute.get("dtype","float64")).lower() not in {"float64","float32"}:
        raise ValueError("compute.dtype must be float64 or float32")
