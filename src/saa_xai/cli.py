from __future__ import annotations

import argparse
import json
import copy
import logging
from pathlib import Path

from .audit import audit_project
from .config import load_config
from .pipeline import run_experiment
from .runtime import resolve_compute_runtime
from .reporting import generate_reports
from .publication import source_publication_preflight, assert_publication_runtime_ready
from .protocol import validate_protocol_budget


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="saa-xai")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--output-root", help="Override output.root from the YAML configuration")
    run.add_argument("--backend", choices=("auto", "cpu", "cuda"), help="Override compute.backend from the YAML configuration")
    fallback = run.add_mutually_exclusive_group()
    fallback.add_argument("--allow-cpu-fallback", dest="allow_cpu_fallback", action="store_true", help="Permit CPU fallback when CUDA cannot be used")
    fallback.add_argument("--no-cpu-fallback", dest="allow_cpu_fallback", action="store_false", help="Refuse CPU fallback")
    run.set_defaults(allow_cpu_fallback=None)
    run.add_argument("--shard-domains", help="Comma-separated subset of configured domains to execute (fingerprint unchanged)")
    run.add_argument("--shard-models", help="Comma-separated subset of configured models to execute")
    run.add_argument("--shard-seeds", help="Seeds to execute: comma list and/or ranges, e.g. 1-15,20")
    merge = sub.add_parser("merge", help="Merge sharded runs of one configuration into one output root")
    merge.add_argument("--config", required=True)
    merge.add_argument("--output-root", required=True)
    merge.add_argument("--allow-incomplete", action="store_true", help="Merge even if configured blocks are missing (diagnostic only)")
    merge.add_argument("shards", nargs="+")
    audit = sub.add_parser("audit")
    audit.add_argument("--root", default=".")
    audit.add_argument("--smoke-output")
    audit.add_argument("--positive-output")
    report = sub.add_parser("report")
    report.add_argument("--output-root", required=True)
    probe = sub.add_parser("cuda-probe")
    probe.add_argument("--config")
    pub = sub.add_parser("publication-preflight")
    pub.add_argument("--config", default="configs/full.yaml")
    pub.add_argument("--source-only", action="store_true")
    cost = sub.add_parser("protocol-cost")
    cost.add_argument("--config", default="configs/full.yaml")
    return parser


def _apply_run_overrides(config, args):
    raw = copy.deepcopy(config.raw)
    changed = False
    if args.output_root:
        raw.setdefault("output", {})["root"] = str(args.output_root)
        changed = True
    if args.backend:
        raw.setdefault("compute", {})["backend"] = str(args.backend)
        # `--backend cuda` means force CUDA unless the caller opts back into fallback.
        if args.backend == "cuda" and args.allow_cpu_fallback is None:
            raw.setdefault("compute", {})["allow_cpu_fallback"] = False
        changed = True
    if args.allow_cpu_fallback is not None:
        raw.setdefault("compute", {})["allow_cpu_fallback"] = bool(args.allow_cpu_fallback)
        changed = True
    return type(config)(raw=raw, path=config.path) if changed else config


def _parse_seed_spec(text):
    seeds = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def _shard_from_args(args):
    shard = {}
    if getattr(args, "shard_domains", None):
        shard["domains"] = [d.strip() for d in args.shard_domains.split(",") if d.strip()]
    if getattr(args, "shard_models", None):
        shard["models"] = [m.strip() for m in args.shard_models.split(",") if m.strip()]
    if getattr(args, "shard_seeds", None):
        shard["seeds"] = _parse_seed_spec(args.shard_seeds)
    return shard or None


def main(argv=None) -> int:
    actual_cli = argv is None
    args = build_parser().parse_args(argv)
    if args.command == "run":
        config = _apply_run_overrides(load_config(args.config), args)
        try:
            run_experiment(config, resume=args.resume, hard_exit=actual_cli, shard=_shard_from_args(args))
        except Exception:
            logger = logging.getLogger("saa_xai")
            if logger.handlers:
                logger.exception("run failed", extra={"stage": "ERROR"})
            raise
        return 0
    if args.command == "merge":
        from .merge import merge_shards
        manifest = merge_shards(load_config(args.config), args.shards, args.output_root, require_complete=not args.allow_incomplete)
        print(json.dumps({k: manifest[k] for k in ("blocks", "missing_blocks", "merge_seconds")}, indent=2))
        return 0
    if args.command == "audit":
        report = audit_project(Path(args.root), Path(args.smoke_output) if args.smoke_output else None, Path(args.positive_output) if args.positive_output else None)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "PASS" else 2
    if args.command == "report":
        paths = generate_reports(Path(args.output_root))
        print(json.dumps([str(path) for path in paths], indent=2))
        return 0
    if args.command == "cuda-probe":
        compute = load_config(args.config).compute if args.config else {"backend": "auto"}
        print(json.dumps(resolve_compute_runtime(compute).manifest(), indent=2))
        return 0
    if args.command == "publication-preflight":
        config = load_config(args.config)
        payload = source_publication_preflight(config) if args.source_only else assert_publication_runtime_ready(config)
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "protocol-cost":
        config = load_config(args.config)
        print(json.dumps(validate_protocol_budget(config.experiment).as_dict(), indent=2))
        return 0
    return 2
