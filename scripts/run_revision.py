#!/usr/bin/env python
"""One-command, resumable execution of the SAA-XAI v0.4.0 revision protocol.

Stages (run in this order; select with --stages):

  main       FULL (or DEMO) experiment, executed as parallel shards (domain x model x seed chunk)
             in <out>/full_v040_shards/ and merged into <out>/full_v040/
  gatecal    exploratory gate-cal scaling study (6 SCM; gate-cal n in {100,250,450}) -> <out>/gatecal_scaling/
  mc         Monte Carlo re-evaluation (512/1024 runs, IR 128, noise x0.5/x1.5)    -> <out>/mc_stability/
  analyses   post-execution analyses (read-only on the runs above)                  -> <out>/full_v040/revision/
  artifacts  values.tex / tables / figures for the paper                            -> <out>/paper_build_v040/

Every stage is idempotent and resumable: re-running the same command skips completed shards/blocks
and continues interrupted ones.  Nothing is ever written to results/full (archived v0.3.4).
Progress is appended to <out>/progress.log and the final verdict to <out>/RUN_STATUS.json.

Examples
  FULL, seeds 1..30, everything (author's run):
      python scripts/run_revision.py --profile full --seeds 30
  DEMO for Code Ocean (CPU, minutes):
      python scripts/run_revision.py --profile demo --output-dir /results/saa_demo_v040
  Only post-analyses + artifacts after the runs finished:
      python scripts/run_revision.py --profile full --stages analyses,artifacts
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

STAGES = ("main", "gatecal", "mc", "analyses", "artifacts")
PROFILES = {
    "full": {"config": "configs/full.yaml", "gatecal_config": "configs/gatecal_scaling.yaml", "default_out": "results",
             "seeds": "1-30", "mc_seeds": "1,2,3", "backend": "auto", "seed_chunk": 5},
    "demo": {"config": "configs/demo_revision.yaml", "gatecal_config": None, "default_out": "results/demo_v040",
             "seeds": "1", "mc_seeds": "1", "backend": "cpu", "seed_chunk": 1},
}
COST = {"random_forest": 4.0, "hist_gb": 1.5, "logistic": 1.0}


class RunError(RuntimeError):
    pass


def parse_seeds(text: str | None) -> list[int]:
    """'30' -> 1..30; '1-30' -> 1..30; '1,2,5-7' -> [1,2,5,6,7]."""
    if text is None or not str(text).strip():
        raise argparse.ArgumentTypeError("empty seed specification")
    text = str(text).strip()
    seeds: list[int] = []
    try:
        if text.isdigit():
            n = int(text)
            if n <= 0:
                raise argparse.ArgumentTypeError("--seeds N requires N >= 1")
            return list(range(1, n + 1))
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if lo > hi:
                    raise argparse.ArgumentTypeError(f"invalid seed range {part!r}")
                seeds.extend(range(lo, hi + 1))
            else:
                seeds.append(int(part))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid seed specification {text!r}: {error}") from error
    if not seeds:
        raise argparse.ArgumentTypeError("no seeds given")
    if any(s <= 0 for s in seeds):
        raise argparse.ArgumentTypeError("seeds must be positive integers")
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must be unique")
    return seeds


class Progress:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, stage: str, message: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [{stage}] {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _python() -> str:
    return sys.executable


def _env() -> dict:
    env = dict(os.environ)
    # One BLAS/OpenMP thread per shard process: shards run in parallel and the
    # scientific computation is single-threaded in every block.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def effective_config(base_config: Path, seeds: list[int], out_dir: Path, name: str, *, mutate=None) -> tuple[Path, dict]:
    """Return the config path to use; writes a derived YAML when seeds (or other fields) change."""
    raw = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    exp = raw["experiment"]
    changed = False
    if [int(s) for s in exp["seeds"]] != list(seeds):
        exp["seeds"] = list(seeds)
        changed = True
        if exp.get("publication_protocol") and len(seeds) != 30:
            exp["publication_protocol"] = False  # the locked publication protocol requires exactly seeds 1..30
    if mutate is not None:
        changed = mutate(raw) or changed
    if not changed:
        return base_config, raw
    target = out_dir / "effective_configs" / f"{name}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    note = f"# Derived from {base_config.as_posix()} by scripts/run_revision.py ({datetime.now():%Y-%m-%d %H:%M}); seeds={seeds[0]}..{seeds[-1]} ({len(seeds)})\n"
    target.write_text(note + yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return target, raw


def _chunks(seeds: list[int], size: int) -> list[list[int]]:
    return [seeds[i:i + size] for i in range(0, len(seeds), max(1, size))]


def _seed_spec(chunk: list[int]) -> str:
    return ",".join(str(s) for s in chunk)


def _unit_done(root: Path) -> bool:
    return (root / "manifests" / "run_manifest.json").is_file()


def run_sharded(*, config: Path, raw: dict, shard_root: Path, merged_root: Path, workers: int, backend: str, seed_chunk: int, log: Progress, stage: str) -> Path:
    exp = raw["experiment"]
    seeds = [int(s) for s in exp["seeds"]]
    units = []
    for d in exp["domains"]:
        for m in exp["models"]:
            for chunk in _chunks(seeds, seed_chunk):
                cost = COST.get(m, 1.0) * len(chunk) * (0.3 if str(d).endswith("_real") else 1.0)
                units.append({"domain": d, "model": m, "seeds": chunk, "cost": cost, "root": shard_root / f"{d}__{m}__s{chunk[0]}-{chunk[-1]}"})
    units.sort(key=lambda u: -u["cost"])
    if merged_root.joinpath("manifests", "run_manifest.json").is_file():
        manifest = json.loads(merged_root.joinpath("manifests", "run_manifest.json").read_text(encoding="utf-8"))
        expected = len(exp["domains"]) * len(exp["models"]) * len(seeds)
        if manifest.get("blocks") == expected and manifest.get("missing_blocks") == 0:
            log(stage, f"already merged ({expected} blocks) in {merged_root}; skipping")
            return merged_root
    shard_root.mkdir(parents=True, exist_ok=True)
    pending = [u for u in units if not _unit_done(u["root"])]
    log(stage, f"{len(units)} shard units ({len(units) - len(pending)} already complete); workers={workers}; backend={backend}; config={config}")
    t0 = time.time()
    done = len(units) - len(pending)

    def execute(u):
        cmd = [_python(), "-m", "saa_xai", "run", "--config", str(config), "--output-root", str(u["root"]),
               "--shard-domains", u["domain"], "--shard-models", u["model"], "--shard-seeds", _seed_spec(u["seeds"])]
        if backend:
            cmd += ["--backend", backend]
            if backend == "cuda":
                cmd += ["--allow-cpu-fallback"]
        resume = (u["root"] / ".saa-output-root.json").is_file()
        logfile = Path(str(u["root"]) + ".log")
        for attempt in (1, 2):
            full = cmd + (["--resume"] if resume else [])
            with logfile.open("a", encoding="utf-8") as fh:
                fh.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} attempt {attempt}: {' '.join(full)}\n"); fh.flush()
                rc = subprocess.call(full, cwd=str(ROOT), env=_env(), stdout=fh, stderr=subprocess.STDOUT)
            if rc == 0 and _unit_done(u["root"]):
                return u
            resume = (u["root"] / ".saa-output-root.json").is_file()
        raise RunError(f"shard {u['root'].name} failed twice; see {logfile}")

    failures = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(execute, u): u for u in pending}
        for fut in as_completed(futures):
            u = futures[fut]
            try:
                fut.result(); done += 1
                rate = (time.time() - t0) / max(1, done - (len(units) - len(pending)))
                log(stage, f"shard {u['root'].name} done ({done}/{len(units)}); elapsed {(time.time() - t0) / 3600:.2f} h")
            except Exception as error:
                failures.append(str(error)); log(stage, f"ERROR {error}")
    if failures:
        raise RunError(f"{len(failures)} shard(s) failed; re-run the same command to resume. First: {failures[0]}")
    log(stage, f"merging {len(units)} shards into {merged_root}")
    cmd = [_python(), "-m", "saa_xai", "merge", "--config", str(config), "--output-root", str(merged_root), *[str(u["root"]) for u in units]]
    rc = subprocess.call(cmd, cwd=str(ROOT), env=_env())
    if rc != 0:
        raise RunError(f"merge failed (exit {rc})")
    log(stage, f"merged into {merged_root}")
    return merged_root


def check_main(merged: Path, raw: dict) -> dict:
    import pandas as pd
    exp = raw["experiment"]
    expected = len(exp["domains"]) * len(exp["models"]) * len(exp["seeds"])
    manifest = json.loads((merged / "manifests" / "run_manifest.json").read_text(encoding="utf-8"))
    rt = pd.read_csv(merged / "csv" / "runtime_metrics.csv", usecols=["dataset", "model", "seed"])
    st = pd.read_csv(merged / "csv" / "statistical_tests.csv")
    return {"blocks_expected": expected, "blocks_found": int(len(rt.drop_duplicates())), "merge_blocks": manifest.get("blocks"),
            "confirmatory_rows": int((st.analysis_role == "confirmatory").sum()), "ok": int(len(rt.drop_duplicates())) == expected and int((st.analysis_role == "confirmatory").sum()) == 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the SAA-XAI v0.4.0 revision protocol (resumable).", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="full", help="full = publication protocol (default); demo = minimal end-to-end check (Code Ocean)")
    ap.add_argument("--seeds", type=parse_seeds, default=None, help="N (=1..N), range 'a-b' or list '1,2,5'; default: full 1-30, demo 1")
    ap.add_argument("--seed-list", type=parse_seeds, default=None, help="alias of --seeds for explicit lists")
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from {','.join(STAGES)} (default: all)")
    ap.add_argument("--output-dir", default=None, help="base output directory (default: full -> results, demo -> results/demo_v040)")
    ap.add_argument("--workers", type=int, default=None, help="parallel shard processes (default: min(12, CPUs-4); demo 2)")
    ap.add_argument("--backend", choices=("auto", "cpu", "cuda"), default=None, help="compute backend (full default auto, demo cpu)")
    ap.add_argument("--mc-seeds", type=parse_seeds, default=None, help="seeds of the MC subsample (default full 1,2,3; demo 1)")
    ap.add_argument("--mc-workers", type=int, default=None, help="parallel MC block workers (default 6; demo 1)")
    ap.add_argument("--compare-with", default=None, help="archived run for the pre/post-patch comparison (default results/full when present)")
    ap.add_argument("--bootstrap", type=int, default=None, help="bootstrap resamples in analyses (full 2000, demo 200)")
    ap.add_argument("--seed-chunk", type=int, default=None, help="seeds per shard unit (full 5)")
    ap.add_argument("--force-analyses", action="store_true", help="recompute analyses even if a successful manifest exists")
    args = ap.parse_args(argv)

    prof = PROFILES[args.profile]
    seeds = args.seed_list or args.seeds or parse_seeds(prof["seeds"])
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f"unknown stage(s) {bad}; valid: {','.join(STAGES)}")
    if args.workers is not None and args.workers < 1:
        ap.error("--workers must be >= 1")
    out = Path(args.output_dir or prof["default_out"])
    if not out.is_absolute():
        out = ROOT / out
    archived = (ROOT / "results" / "full").resolve()
    for sub in ("full_v040", "full_v040_shards", "gatecal_scaling", "gatecal_scaling_shards", "mc_stability"):
        if (out / sub).resolve() == archived:
            ap.error("refusing to write into results/full (archived v0.3.4)")
    workers = args.workers or (2 if args.profile == "demo" else max(1, min(12, (os.cpu_count() or 8) - 4)))
    backend = args.backend or prof["backend"]
    bootstrap = args.bootstrap or (200 if args.profile == "demo" else 2000)
    seed_chunk = args.seed_chunk or prof["seed_chunk"]
    mc_seeds = args.mc_seeds or parse_seeds(prof["mc_seeds"])
    mc_workers = args.mc_workers or (1 if args.profile == "demo" else 6)
    out.mkdir(parents=True, exist_ok=True)
    log = Progress(out / "progress.log")
    status = {"profile": args.profile, "seeds": seeds, "stages": stages, "output_dir": str(out), "started": datetime.now().isoformat(timespec="seconds"), "results": {}}
    log("START", f"profile={args.profile} seeds={seeds[0]}..{seeds[-1]} (n={len(seeds)}) stages={','.join(stages)} out={out} workers={workers} backend={backend}")

    def mutate_demo(raw):
        if args.profile != "demo":
            return False
        if importlib.util.find_spec("reachml") is None:
            exp = raw["experiment"]
            exp["baseline_methods"] = [b for b in exp["baseline_methods"] if b != "reachml_responsiveness_official"]
            exp["primary_comparator"] = exp["baseline_methods"][0]
            log("CONFIG", "reachml not installed: DEMO drops the ReachML comparator")
            return True
        return False

    base_cfg = ROOT / prof["config"]
    cfg_path, raw = effective_config(base_cfg, seeds, out, f"{args.profile}_main", mutate=mutate_demo)
    full_root = out / "full_v040"; gatecal_root = out / "gatecal_scaling"; mc_root = out / "mc_stability"
    analysis_root = full_root / "revision"; paper_root = out / "paper_build_v040"
    try:
        if "main" in stages:
            log("MAIN", f"config={cfg_path} (fingerprint recorded in run_manifest.json)")
            run_sharded(config=cfg_path, raw=raw, shard_root=out / "full_v040_shards", merged_root=full_root, workers=workers,
                        backend=backend, seed_chunk=seed_chunk, log=log, stage="MAIN")
            status["results"]["main"] = check_main(full_root, raw)
            log("MAIN", json.dumps(status["results"]["main"]))
        if "gatecal" in stages:
            if prof["gatecal_config"]:
                g_cfg, g_raw = effective_config(ROOT / prof["gatecal_config"], seeds, out, "gatecal_scaling")
            else:
                def mutate_gc(r):
                    e = r["experiment"]
                    cap = int(e["max_recourse_instances_per_split"])
                    e["domains"] = list(e["primary_inference_domains"]); e["cross_generator"] = False; e["shift_magnitudes"] = []
                    e["split_instance_caps"] = {"gate_cal": 3 * cap}; e["gate_cal_extra_samples"] = 10 * cap; e["gate_cal_size_grid"] = [cap, 2 * cap, 3 * cap]
                    r["profile"] = "exploratory"
                    mutate_demo(r)
                    return True
                g_cfg, g_raw = effective_config(base_cfg, seeds, out, "demo_gatecal_scaling", mutate=mutate_gc)
            run_sharded(config=g_cfg, raw=g_raw, shard_root=out / "gatecal_scaling_shards", merged_root=gatecal_root, workers=workers,
                        backend=backend, seed_chunk=seed_chunk, log=log, stage="GATECAL")
            status["results"]["gatecal"] = check_main(gatecal_root, g_raw)
        if "mc" in stages:
            if not full_root.joinpath("manifests", "run_manifest.json").is_file():
                raise RunError("MC stage needs the completed main run (stage 'main')")
            mc_s = [s for s in mc_seeds if s in seeds] or [seeds[0]]
            log("MC", f"seeds={mc_s} workers={mc_workers} -> {mc_root}")
            cmd = [_python(), "-m", "saa_xai.revision.mc_study", "--source", str(full_root), "--config", str(cfg_path), "--out", str(mc_root),
                   "--seeds", ",".join(map(str, mc_s)), "--workers", str(mc_workers), "--backend", backend]
            with (out / "mc_stability.log").open("a", encoding="utf-8") as fh:
                rc = subprocess.call(cmd, cwd=str(ROOT), env=_env(), stdout=fh, stderr=subprocess.STDOUT)
            if rc != 0:
                raise RunError(f"MC study failed (exit {rc}); see {out / 'mc_stability.log'}")
            status["results"]["mc"] = json.loads((mc_root / "manifests" / "mc_manifest.json").read_text(encoding="utf-8"))["reproduction_check"]
            log("MC", json.dumps(status["results"]["mc"]))
        if "analyses" in stages:
            manifest = analysis_root / "manifests" / "analyses_manifest.json"
            fresh_needed = args.force_analyses or not manifest.is_file() or any(v["status"] == "error" for v in json.loads(manifest.read_text(encoding="utf-8"))["analyses"].values())
            if fresh_needed:
                compare = Path(args.compare_with) if args.compare_with else (ROOT / "results" / "full" if args.profile == "full" and (ROOT / "results" / "full" / "csv").is_dir() else None)
                cmd = [_python(), "-m", "saa_xai.revision.run_all", "--results", str(full_root), "--out", str(analysis_root), "--config", str(cfg_path), "--bootstrap", str(bootstrap)]
                if gatecal_root.joinpath("csv", "gatecal_scaling_results.csv").is_file():
                    cmd += ["--gatecal", str(gatecal_root)]
                if mc_root.joinpath("csv", "mc_agreement.csv").is_file():
                    cmd += ["--mc", str(mc_root)]
                if compare is not None:
                    cmd += ["--compare-with", str(compare)]
                if args.profile == "demo":
                    cmd += ["--replicates", "20"]
                log("ANALYSES", " ".join(cmd[2:]))
                with (out / "analyses.log").open("a", encoding="utf-8") as fh:
                    rc = subprocess.call(cmd, cwd=str(ROOT), env=_env(), stdout=fh, stderr=subprocess.STDOUT)
                if rc != 0:
                    log("ANALYSES", f"some analyses reported errors (exit {rc}); see {manifest}")
            st = json.loads(manifest.read_text(encoding="utf-8"))["analyses"]
            status["results"]["analyses"] = {k: v["status"] for k, v in st.items()}
            log("ANALYSES", json.dumps(status["results"]["analyses"]))
        if "artifacts" in stages:
            contract = ROOT.parent / "INTERFACE_RESULTADOS.md"
            cmd = [_python(), str(ROOT / "scripts" / "build_paper_artifacts.py"), "--analysis", str(analysis_root), "--target", str(paper_root)]
            if contract.is_file():
                cmd += ["--contract", str(contract)]
            rc = subprocess.call(cmd, cwd=str(ROOT), env=_env())
            if rc != 0:
                raise RunError(f"build_paper_artifacts failed (exit {rc})")
            status["results"]["artifacts"] = {"values_tex": str(paper_root / "generated" / "values.tex"), "exists": (paper_root / "generated" / "values.tex").is_file()}
            paper = ROOT.parent / "overleaf"
            if (paper / "generated" / "placeholders.tex").is_file():
                sys.path.insert(0, str(ROOT / "scripts"))
                import check_paper_contract  # read-only on the paper tree
                rep = check_paper_contract.check(paper, paper_root)
                (paper_root / "contract_check.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
                status["results"]["contract_check"] = {k: rep[k] for k in ("ok", "missing_keys", "missing_tables", "missing_figures")}
                status["results"]["contract_check"]["required_keys_without_value"] = rep.get("required_keys_without_value", [])
                log("ARTIFACTS", f"paper contract check: ok={rep['ok']} missing_keys={len(rep['missing_keys'])} missing_tables={len(rep['missing_tables'])} missing_figures={len(rep['missing_figures'])}")
                if args.profile == "full" and not rep["ok"]:
                    status["results"]["artifacts"]["exists"] = False
                import check_latex_layout  # compiles a COPY of the paper; the paper tree is read-only
                lay = check_latex_layout.check(paper, paper_root, out / "latex_check")
                (paper_root / "latex_layout_check.json").write_text(json.dumps(lay, indent=2), encoding="utf-8")
                if lay.get("status") == "ok":
                    status["results"]["latex_layout"] = {"boxes_total": lay["boxes_total"], "boxes_in_generated_tables": lay["boxes_in_generated_tables"],
                                                         "compile_errors": lay["compile_errors"]}
                    log("ARTIFACTS", f"LaTeX layout check: boxes_total={lay['boxes_total']} in generated tables={lay['boxes_in_generated_tables']} errors={lay['compile_errors']}")
                else:
                    status["results"]["latex_layout"] = lay
                    log("ARTIFACTS", f"LaTeX layout check skipped: {lay.get('reason')}")
            log("ARTIFACTS", json.dumps(status["results"]["artifacts"]))
        ok = True
        for name, res in status["results"].items():
            if name in ("main", "gatecal") and not res.get("ok", False):
                ok = False
            if name == "analyses" and any(v == "error" for v in res.values()):
                ok = False
            if name == "mc" and (res.get("label_mismatches", 1) != 0 or res.get("order_ambiguous_unreproduced", 0) != 0):
                ok = False
            if name == "artifacts" and not res.get("exists"):
                ok = False
        status["verdict"] = "SUCCESS" if ok else "FAILURE"
    except RunError as error:
        status["verdict"] = "FAILURE"; status["error"] = str(error)
        log("ERROR", str(error))
    status["finished"] = datetime.now().isoformat(timespec="seconds")
    (out / "RUN_STATUS.json").write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    log("END", f"verdict={status['verdict']} (details: {out / 'RUN_STATUS.json'})")
    return 0 if status["verdict"] == "SUCCESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
