"""Run every post-execution revision analysis against one completed run (read-only).

Usage::

    python -m saa_xai.revision.run_all --results results/full_v040 --out results/full_v040/revision \
        [--gatecal results/gatecal_scaling] [--mc results/mc_stability] [--compare-with results/full] \
        [--config configs/full.yaml] [--only main,design] [--bootstrap 2000]

Analyses that need artifacts absent from the run (e.g. supervised comparators on
v0.3.4 outputs) are skipped and listed in ``manifests/analyses_manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from .common import Ctx
from .data import RunData

ANALYSES = ["main", "statistics", "calibration", "logo", "runtime", "heterogeneity", "heterogeneity_aurc", "matched", "design", "overlap",
            "label_stability", "sensitivity", "family_size", "iid", "dependence", "stages", "supervised", "reachml", "gatecal", "mc", "worked_example",
            "protocol", "patch_check", "patch_prepost"]


def run_all(*, results: Path, out: Path, gatecal: Path | None = None, mc: Path | None = None, compare_with: Path | None = None,
            config: Path | None = None, only: list[str] | None = None, bootstrap: int = 2000, replicates: int = 200,
            fail_fast: bool = False) -> dict:
    from . import analyses_design as D, analyses_main as M, analyses_misc as X, analyses_v040 as V
    run = RunData(results)
    cfg = None
    if config is not None:
        from ..config import load_config
        cfg = load_config(config)
    exp = cfg.experiment if cfg else {}
    ctx = Ctx(run=run, out=Path(out), bootstrap=bootstrap, min_gate_accept=int(exp.get("min_gate_accept", 20)),
              delta=float(exp.get("confidence_delta", 0.05)), threshold_points=int(exp.get("threshold_grid_points", 5)),
              oracle_samples=int(exp.get("oracle_samples", 128)))
    plan = {
        "main": lambda: M.main_results(ctx), "statistics": lambda: M.statistics_keys(ctx), "calibration": lambda: M.calibration_shift_keys(ctx),
        "logo": lambda: M.logo(ctx), "runtime": lambda: M.runtime(ctx), "heterogeneity": lambda: M.heterogeneity(ctx),
        "heterogeneity_aurc": lambda: M.heterogeneity_aurc(ctx), "family_size": lambda: D.family_size_sensitivity(ctx), "dependence": lambda: D.dependence(ctx),
        "matched": lambda: M.matched_coverage(ctx), "design": lambda: D.design(ctx), "overlap": lambda: D.overlap(ctx),
        "label_stability": lambda: D.label_stability(ctx, replicates=replicates), "sensitivity": lambda: D.sensitivity(ctx),
        "iid": lambda: D.iid(ctx), "stages": lambda: D.stage_decomposition(ctx), "supervised": lambda: V.supervised(ctx),
        "reachml": lambda: V.reachml_aggregation(ctx), "gatecal": (lambda: V.gatecal_scaling(ctx, gatecal)) if gatecal else None,
        "mc": (lambda: V.mc_stability(ctx, mc)) if mc else None, "worked_example": lambda: X.worked_example(ctx),
        "protocol": lambda: X.protocol_tables(ctx, config), "patch_check": (lambda: X.patch_branch_check(ctx, config)) if config else None,
        "patch_prepost": (lambda: X.patch_prepost(ctx, compare_with)) if compare_with else None,
    }
    status = {}
    for name in ANALYSES:
        if only and name not in only:
            continue
        fn = plan.get(name)
        if fn is None:
            status[name] = {"status": "skipped", "reason": "required input not supplied"}
            continue
        t0 = time.time()
        try:
            result = fn()
            status[name] = {"status": "skipped" if result is False else "ok", "seconds": round(time.time() - t0, 1)}
            if result is False:
                status[name]["reason"] = "required v0.4.0 artifact absent"
        except Exception as error:  # keep going; report precisely
            status[name] = {"status": "error", "seconds": round(time.time() - t0, 1), "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
            if fail_fast:
                raise
        print(f"[ANALYSIS] {name}: {status[name]['status']} ({status[name].get('seconds', 0)}s)", flush=True)
    manifest = {"results": str(results), "out": str(out), "gatecal": str(gatecal) if gatecal else None, "mc": str(mc) if mc else None,
                "compare_with": str(compare_with) if compare_with else None, "config": str(config) if config else None,
                "analyses": status, "notes": ctx.notes, "bootstrap": bootstrap}
    (Path(out) / "manifests").mkdir(parents=True, exist_ok=True)
    (Path(out) / "manifests" / "analyses_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Post-execution revision analyses (read-only on --results).")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gatecal")
    ap.add_argument("--mc")
    ap.add_argument("--compare-with")
    ap.add_argument("--config")
    ap.add_argument("--only")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--replicates", type=int, default=200)
    ap.add_argument("--fail-fast", action="store_true")
    a = ap.parse_args(argv)
    m = run_all(results=Path(a.results), out=Path(a.out), gatecal=Path(a.gatecal) if a.gatecal else None, mc=Path(a.mc) if a.mc else None,
                compare_with=Path(a.compare_with) if a.compare_with else None, config=Path(a.config) if a.config else None,
                only=a.only.split(",") if a.only else None, bootstrap=a.bootstrap, replicates=a.replicates, fail_fast=a.fail_fast)
    errors = [k for k, v in m["analyses"].items() if v["status"] == "error"]
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
