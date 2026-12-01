"""Monte Carlo re-evaluation of the protocol label and execution-noise sensitivity (R1.8, R3.M4).

For a stratified subsample of known-SCM blocks (all domains x models x the
selected seeds) the study deterministically rebuilds the data, the split and
the fitted predictor of each block, re-reads every persisted candidate
(original state, proposed state, direct intervention) and:

1. re-runs the 128-execution oracle and the 32-execution IR with the original
   RNG streams and checks that the persisted label/IR are reproduced;
2. relabels every candidate with 512 and 1024 executions (independent RNG);
3. recomputes IR with 128 executions;
4. relabels and recomputes IR with the execution-noise scale multiplied by
   0.5 and 1.5 (candidates held fixed);
5. refits the complete SAA pipeline for every variant and recertifies.

Candidates are never regenerated, so differences isolate the Monte Carlo
budget / noise assumption.  Results: ``<out>/csv/mc_candidates.csv``,
``mc_agreement.csv``, ``mc_certification.csv``, ``manifests/mc_manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ("base_128", "oracle_512", "oracle_1024", "ir_128", "noise_x0.5", "noise_x1.5")


def _cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _block_job(payload: dict) -> pd.DataFrame:
    from ..config import load_config
    from ..domains import get_domain
    from ..evidence import implementation_robustness_score
    from ..models import make_model
    from ..oracle import SCMActionabilityOracle
    from ..rng import derived_seed, numpy_rng
    from ..runtime import resolve_compute_runtime
    from ..splits import stratified_five_way_split
    from ..types import CandidateRecourse

    cfg = load_config(payload["config"])
    exp = cfg.experiment
    runtime = resolve_compute_runtime({**cfg.compute, "backend": payload["backend"], "allow_cpu_fallback": True})
    dataset, model_name, seed = payload["dataset"], payload["model"], int(payload["seed"])
    domain = get_domain(dataset)
    X, y = domain.sample(int(exp["samples_per_domain"]), numpy_rng(seed, dataset, "data"))
    split = stratified_five_way_split(y, dict(exp["split_proportions"]), seed=derived_seed(seed, dataset, "split"))
    model = make_model(model_name, seed).fit(X[split.predictor_train], y[split.predictor_train]).attach_runtime(runtime)
    n_base = int(exp.get("oracle_samples", 128)); r_base = int(exp.get("robustness_samples", 32))
    thr = float(exp.get("oracle_success_threshold", 0.8))
    ctx0 = domain.context
    contexts = {f: replace(ctx0, execution_noise_scale=ctx0.execution_noise_scale * f) for f in (0.5, 1.5)}
    oracles = {
        "base": SCMActionabilityOracle(domain.scm, model, ctx0, n_samples=n_base, success_threshold=thr),
        512: SCMActionabilityOracle(domain.scm, model, ctx0, n_samples=512, success_threshold=thr),
        1024: SCMActionabilityOracle(domain.scm, model, ctx0, n_samples=1024, success_threshold=thr),
        0.5: SCMActionabilityOracle(domain.scm, model, contexts[0.5], n_samples=n_base, success_threshold=thr),
        1.5: SCMActionabilityOracle(domain.scm, model, contexts[1.5], n_samples=n_base, success_threshold=thr),
    }
    rows = []
    frame: pd.DataFrame = payload["candidates"]
    for r in frame.itertuples(index=False):
        split_name, index = str(r.instance_id).split(":", 1)
        index = int(index)
        intervention = {int(k): float(v) for k, v in json.loads(r.intervention).items()}
        cand = CandidateRecourse(np.asarray(json.loads(r.original), float), np.asarray(json.loads(r.proposed), float), int(r.target_class), r.generator, r.instance_id, intervention=intervention)
        g = r.generator
        base = oracles["base"].evaluate(cand, numpy_rng(seed, split_name, g, index, "oracle"))
        ir32 = implementation_robustness_score(cand, model, ctx0, numpy_rng(seed, split_name, g, index, "evidence"), n_samples=r_base, scm=domain.scm)
        o512 = oracles[512].evaluate(cand, numpy_rng(seed, split_name, g, index, "oracle", "mc512"))
        o1024 = oracles[1024].evaluate(cand, numpy_rng(seed, split_name, g, index, "oracle", "mc1024"))
        ir128 = implementation_robustness_score(cand, model, ctx0, numpy_rng(seed, split_name, g, index, "evidence", "ir128"), n_samples=128, scm=domain.scm)
        rec = {"dataset": dataset, "model": model_name, "seed": seed, "split": r.split, "generator": g, "instance_id": r.instance_id,
               "label_128_rerun": base.actionable, "s_128_rerun": base.success_probability, "ir_32_rerun": ir32,
               "label_512": o512.actionable, "s_512": o512.success_probability, "label_1024": o1024.actionable, "s_1024": o1024.success_probability, "ir_128": ir128}
        for f, tag in ((0.5, "noise05"), (1.5, "noise15")):
            o = oracles[f].evaluate(cand, numpy_rng(seed, split_name, g, index, "oracle", "noise", f))
            rec[f"label_{tag}"] = o.actionable; rec[f"s_{tag}"] = o.success_probability
            rec[f"ir_{tag}"] = implementation_robustness_score(cand, model, contexts[f], numpy_rng(seed, split_name, g, index, "evidence", "noise", f), n_samples=r_base, scm=domain.scm)
        rows.append(rec)
    return pd.DataFrame(rows)


def run_mc_study(*, source: Path, config: Path, out: Path, seeds=(1, 2, 3), models=None, domains=None, workers: int = 4, backend: str = "auto", resume: bool = True) -> dict:
    from ..config import load_config
    from ..domains import primary_inference_domains
    from .data import RunData, _read
    from .refit import evaluate_certification, refit_all_blocks

    source = Path(source); out = Path(out)
    (out / "csv").mkdir(parents=True, exist_ok=True); (out / "manifests").mkdir(parents=True, exist_ok=True); (out / "blocks").mkdir(parents=True, exist_ok=True)
    cfg = load_config(config)
    domains = list(domains or primary_inference_domains())
    models = list(models or cfg.experiment["models"])
    seeds = [int(s) for s in seeds]
    t0 = time.time()
    todo = [(d, m, s) for d in domains for m in models for s in seeds]
    pending = [b for b in todo if not (out / "blocks" / f"{b[0]}__{b[1]}__{b[2]}.csv").exists() or not resume]
    if pending:
        wanted = {(d, m, s) for d, m, s in pending}
        rec = _read(source / "csv" / "candidate_recourses.csv", ["dataset", "model", "seed", "split", "generator", "instance_id", "original", "proposed", "intervention", "target_class"],
                    {"dataset": sorted({d for d, _, _ in pending}), "model": sorted({m for _, m, _ in pending}), "seed": lambda s: s.isin(sorted({x for _, _, x in pending}))})
        payloads = []
        for (d, m, s), g in rec.groupby(["dataset", "model", "seed"], sort=False):
            if (d, m, int(s)) in wanted:
                payloads.append({"config": str(config), "backend": backend, "dataset": d, "model": m, "seed": int(s), "candidates": g})
        del rec
        def _save(result: pd.DataFrame, p: dict):
            path = out / "blocks" / f"{p['dataset']}__{p['model']}__{p['seed']}.csv"
            tmp = path.with_suffix(".tmp")
            result.to_csv(tmp, index=False); os.replace(tmp, path)
            print(f"[MC] block {p['dataset']}/{p['model']}/seed{p['seed']} candidates={len(result)} elapsed={time.time() - t0:.0f}s", flush=True)
        if workers <= 1:
            for p in payloads:
                _save(_block_job(p), p)
        else:
            with ProcessPoolExecutor(max_workers=int(workers)) as pool:
                futures = {pool.submit(_block_job, p): p for p in payloads}
                for fut in futures:
                    _save(fut.result(), futures[fut])
    mc = pd.concat([pd.read_csv(out / "blocks" / f"{d}__{m}__{s}.csv") for d, m, s in todo], ignore_index=True)
    run = RunData(source)
    cand = run.candidates
    cand = cand[cand.dataset.isin(domains) & cand.model.isin(models) & cand.seed.isin(seeds)]
    merged = cand.merge(mc, on=["dataset", "model", "seed", "split", "generator", "instance_id"], how="inner", validate="one_to_one")
    merged.to_csv(out / "csv" / "mc_candidates.csv", index=False)
    base_y = merged.actionable.to_numpy(bool)
    repro = {"label_mismatches": int((merged.label_128_rerun.astype(bool) != base_y).sum()),
             "s_max_abs_diff": float((merged.s_128_rerun - merged.success_probability).abs().max()),
             "ir_max_abs_diff": float((merged.ir_32_rerun - merged.implementation_robustness).abs().max())}
    variants = {
        "base_128": (base_y, merged.implementation_robustness.to_numpy(float)),
        "oracle_512": (merged.label_512.astype(bool).to_numpy(), merged.implementation_robustness.to_numpy(float)),
        "oracle_1024": (merged.label_1024.astype(bool).to_numpy(), merged.implementation_robustness.to_numpy(float)),
        "ir_128": (base_y, merged.ir_128.to_numpy(float)),
        "noise_x0.5": (merged.label_noise05.astype(bool).to_numpy(), merged.ir_noise05.to_numpy(float)),
        "noise_x1.5": (merged.label_noise15.astype(bool).to_numpy(), merged.ir_noise15.to_numpy(float)),
    }
    agree_rows, cert_rows = [], []
    for name, (labels, ir) in variants.items():
        row = {"variant": name, "agreement": float(np.mean(labels == base_y)), "kappa": _cohen_kappa(labels, base_y), "failure_rate": float(np.mean(~labels)),
               "ir_correlation": float(np.corrcoef(ir, merged.implementation_robustness)[0, 1])}
        agree_rows.append(row)
        frame = merged.assign(_y=labels, implementation_robustness=ir)
        scored = refit_all_blocks(frame, label="_y", out_col="_score", raw_col=None)
        res = evaluate_certification(scored, "_score", alphas=tuple(float(a) for a in cfg.experiment["risk_budgets"]), label="_y",
                                     delta=float(cfg.experiment.get("confidence_delta", 0.05)), min_accept=int(cfg.experiment.get("min_gate_accept", 20)),
                                     points=int(cfg.experiment.get("threshold_grid_points", 5)), extra={"variant": name})
        cert_rows.append(res)
    pd.DataFrame(agree_rows).to_csv(out / "csv" / "mc_agreement.csv", index=False)
    pd.concat(cert_rows, ignore_index=True).to_csv(out / "csv" / "mc_certification.csv", index=False)
    manifest = {"source": str(source), "config": str(config), "domains": domains, "models": models, "seeds": seeds, "blocks": len(todo),
                "candidates": int(len(merged)), "reproduction_check": repro, "seconds": time.time() - t0, "backend": backend,
                "variants": list(VARIANTS)}
    (out / "manifests" / "mc_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="completed run root with candidate/evidence/label CSVs")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--models", default=None)
    ap.add_argument("--domains", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    manifest = run_mc_study(source=Path(args.source), config=Path(args.config), out=Path(args.out), seeds=seeds,
                            models=args.models.split(",") if args.models else None, domains=args.domains.split(",") if args.domains else None,
                            workers=args.workers, backend=args.backend)
    print(json.dumps({k: manifest[k] for k in ("blocks", "candidates", "reproduction_check", "seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
