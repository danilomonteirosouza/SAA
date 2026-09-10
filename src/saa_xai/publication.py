from __future__ import annotations

import importlib.metadata
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from .config import Config
from .domains import primary_domain_protocol
from .protocol import validate_protocol_budget

REACHML_VERSION = "0.2.0a1"
REACHML_REVISION = "d8cf19f9ce098446acda27b5f10b3faaeb25c5b9"
REACHML_WHEEL_SHA256 = "04e38fde936097462a93a8d04d8986adafb3b47f3f16414ac7c189f25f523675"
REACHML_REPOSITORY = "https://github.com/ustunb/reachml"


def _project_root(config: Config) -> Path:
    path = config.path.resolve()
    return path.parent.parent if path.parent.name == "configs" else Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected YAML mapping: {path}")
    return payload


def _resolve(config: Config, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else _project_root(config) / p


def source_publication_preflight(config: Config) -> dict[str, Any]:
    """Validate publication contracts without requiring external packages installed."""
    if config.profile != "full" or not bool(config.experiment.get("publication_protocol", False)):
        raise RuntimeError("Publication preflight requires a full publication_protocol config")
    exp = config.experiment
    cost = validate_protocol_budget(exp)
    req_path = _resolve(config, str(exp["publication_requirements"]))
    lock_path = _resolve(config, str(exp["dependency_lock"]))
    primary_path = _resolve(config, str(exp["primary_domain_manifest"]))
    for p in (req_path, lock_path, primary_path):
        if not p.is_file():
            raise RuntimeError(f"Required publication file is missing: {p}")
    req = _load_yaml(req_path); lock = _load_yaml(lock_path); primary = _load_yaml(primary_path)
    root = _project_root(config)
    expected_full = (root / str(req.get("required_full_config", ""))).resolve()
    if not expected_full.is_file():
        raise RuntimeError("Publication requirements point to a missing FULL config")
    expected_cfg = __import__("saa_xai.config", fromlist=["load_config"]).load_config(expected_full)

    # Backend selection and CPU fallback policy are execution controls, not
    # scientific protocol choices.  A publication run may switch between the
    # locked config's auto backend and an explicit CPU/CUDA backend without
    # invalidating the protocol seal.  All other compute settings (dtype,
    # determinism and batch bounds) remain locked, as do all experiment fields.
    normalized_raw = __import__("copy").deepcopy(config.raw)
    normalized_compute = normalized_raw.setdefault("compute", {})
    expected_compute = expected_cfg.raw.get("compute", {})
    for key in ("backend", "allow_cpu_fallback"):
        if key in expected_compute:
            normalized_compute[key] = expected_compute[key]
        else:
            normalized_compute.pop(key, None)
    normalized_cfg = Config(raw=normalized_raw, path=config.path)
    if expected_cfg.scientific_fingerprint != normalized_cfg.scientific_fingerprint:
        raise RuntimeError(
            "Publication config differs scientifically from the locked FULL protocol; "
            "only output.root, compute.backend and compute.allow_cpu_fallback may differ"
        )
    if str(req.get("readiness_name", "")) != "PUBLICATION_READY":
        raise RuntimeError("Publication readiness contract name is invalid")
    if not bool(req.get("positive_release_test_required", False)) or not bool(req.get("archive_dynamic_audit_required", False)):
        raise RuntimeError("Publication requirements must mandate positive-release and archive dynamic audit")

    required_gate = set(map(str, req.get("required_gate_baselines", [])))
    configured_gate = set(map(str, exp.get("baseline_methods", [])))
    missing_gate = sorted(required_gate - configured_gate)
    if missing_gate:
        raise RuntimeError(f"Publication gate baselines missing from FULL: {missing_gate}")
    required_gen = set(map(str, req.get("required_generator_families", [])))
    configured_gen = set(map(str, exp.get("generators", [])))
    missing_gen = sorted(required_gen - configured_gen)
    if missing_gen:
        raise RuntimeError(f"Publication generator families missing from FULL: {missing_gen}")
    if str(exp.get("primary_comparator")) != str(req.get("required_primary_baseline")):
        raise RuntimeError("FULL primary comparator does not match publication requirements")

    reach = dict(lock.get("external_packages", {}).get("reachml", {}))
    expected = {
        "version": REACHML_VERSION,
        "repository": REACHML_REPOSITORY,
        "revision": REACHML_REVISION,
        "wheel_sha256": REACHML_WHEEL_SHA256,
    }
    for key, value in expected.items():
        if str(reach.get(key, "")) != value:
            raise RuntimeError(f"ReachML dependency lock mismatch for {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(reach.get("revision", ""))):
        raise RuntimeError("ReachML revision must be a full immutable SHA-1")
    if not re.fullmatch(r"[0-9a-f]{64}", str(reach.get("wheel_sha256", ""))):
        raise RuntimeError("ReachML wheel hash must be SHA-256")

    actual_primary = primary_domain_protocol()
    locked_primary = dict(primary.get("domains", {}))
    if set(locked_primary) != set(actual_primary):
        raise RuntimeError("Primary-domain manifest domain set differs from implementation")
    for name, spec in actual_primary.items():
        locked = dict(locked_primary[name])
        if locked.get("sha256") != spec["sha256"] or locked.get("target_kind") != spec["target_kind"]:
            raise RuntimeError(f"Primary-domain manifest mismatch: {name}")
    kinds = {str(v["target_kind"]) for v in actual_primary.values()}
    if len(kinds) < 5 or kinds == {"linear"}:
        raise RuntimeError("Primary SCM target mechanisms lack required nonlinear diversity")

    # Placeholders are a hard release blocker in publication configuration files.
    placeholder_hits = []
    for base in (root / "configs", root / "docs"):
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".md", ".txt"}:
                text = p.read_text(encoding="utf-8", errors="replace")
                if "PIN_IMMUTABLE" in text or "PIN_OFFICIAL" in text or "your_icarma_wrapper" in text or "your_responsiveness_wrapper" in text:
                    placeholder_hits.append(str(p.relative_to(root)))
    if placeholder_hits:
        raise RuntimeError(f"Publication placeholders remain: {placeholder_hits}")
    req_txt=(root/"requirements.txt")
    if not req_txt.is_file() or f"reachml=={REACHML_VERSION}" not in req_txt.read_text(encoding="utf-8"):
        raise RuntimeError("requirements.txt does not pin the required ReachML version")

    return {
        "status": "SOURCE_PUBLICATION_READY",
        "requirements": str(req_path.relative_to(root)),
        "dependency_lock": str(lock_path.relative_to(root)),
        "primary_domain_manifest": str(primary_path.relative_to(root)),
        "reachml": expected,
        "primary_target_kinds": sorted(kinds),
        "protocol_cost": cost.as_dict(),
        "icarma_status": req.get("icarma_2026", {}),
    }


def assert_publication_runtime_ready(config: Config) -> dict[str, Any]:
    """Fail before a FULL run when its pinned external dependency is unavailable."""
    payload = source_publication_preflight(config)
    if not (sys.version_info >= (3, 10) and sys.version_info < (3, 13)):
        raise RuntimeError("Publication FULL with reachml requires Python >=3.10,<3.13")
    try:
        version = importlib.metadata.version("reachml")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "FULL publication run requires reachml==0.2.0a1. "
            "Install requirements.txt before execution."
        ) from error
    if version != REACHML_VERSION:
        raise RuntimeError(f"FULL requires reachml=={REACHML_VERSION}; found {version}")
    try:
        from importlib import import_module
        reachml=import_module("reachml")
    except Exception as error:
        raise RuntimeError("Pinned reachml metadata exists but the package cannot be imported") from error
    missing=[name for name in ("ActionSet","ResponsivenessScorer") if not hasattr(reachml,name)]
    if missing:
        raise RuntimeError(f"Pinned reachml package lacks required API: {missing}")
    payload["status"] = "RUN_PUBLICATION_READY"
    payload["installed_reachml_version"] = version
    return payload
