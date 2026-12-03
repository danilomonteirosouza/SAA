"""Monte Carlo re-evaluation of the protocol label and execution-noise sensitivity (R1.8, R3.M4).

For a stratified subsample of known-SCM blocks (all domains x models x the
selected seeds) the study deterministically rebuilds the data, the split and
the fitted predictor of each block, re-reads every persisted candidate
(original state, proposed state, direct intervention) and:

1. re-runs the 128-execution oracle and the 32-execution IR with the original
   RNG streams and checks that the persisted label/IR are reproduced exactly
   (for multi-feature MOEA candidates, whose intervention key order is not
   persisted, the oracle is replayed under every key order and one must match;
   see ``ORDER_DEPENDENT_GENERATORS``);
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


# Generators whose persisted intervention cannot be replayed with the original
# execution-noise assignment.  The oracle draws one noise column per intervened
# feature in the *insertion order* of the intervention dict, while
# candidate_recourses.csv stores the dict with sorted keys.  Every generator
# except the MOEA reference inserts keys in ascending order, so the persisted
# order equals the original one; the MOEA reference inserts keys in the random
# order of its mutations, so for its candidates with >= 2 intervened features
# the re-run assigns the same i.i.d. draws to permuted features.  The persisted
# labels are not affected (they come from the pipeline itself); only the exact
# replay of those candidates from the CSV is impossible.  The IR re-run is
# order-invariant (it iterates the sorted changed features) and is checked on
# every candidate.
ORDER_DEPENDENT_GENERATORS = frozenset({"causal_moea_reference"})
_KEYS = ["dataset", "model", "seed", "split", "generator", "instance_id"]


def _intervention_sizes(source: Path, domains, models, seeds) -> pd.DataFrame:
    from .data import _read
    rec = _read(Path(source) / "csv" / "candidate_recourses.csv", _KEYS + ["intervention"],
                {"dataset": list(domains), "model": list(models), "seed": lambda s: s.isin(list(seeds))})
    rec["n_intervened"] = rec["intervention"].map(lambda s: len(json.loads(s)) if isinstance(s, str) else 0)
    return rec[_KEYS + ["n_intervened"]]


def _replay_order_ambiguous(source: Path, config: Path, backend: str, keys: pd.DataFrame) -> pd.DataFrame:
    """Re-run the 128-execution oracle of each order-ambiguous candidate under every
    insertion order of its intervened features (original RNG stream).

    Returns one row per candidate with ``reproduced`` = some order reproduces the
    persisted success probability and label exactly.  This verifies that the
    persisted values are exactly the pipeline's output and that the only source of
    replay differences is the unpersisted key order.
    """
    from itertools import permutations
    from ..config import load_config
    from ..domains import get_domain
    from ..models import make_model
    from ..oracle import SCMActionabilityOracle
    from ..rng import derived_seed, numpy_rng
    from ..runtime import resolve_compute_runtime
    from ..splits import stratified_five_way_split
    from ..types import CandidateRecourse
    from .data import _read

    if keys.empty:
        return pd.DataFrame(columns=_KEYS + ["reproduced", "orders_tried"])
    cfg = load_config(config)
    exp = cfg.experiment
    runtime = resolve_compute_runtime({**cfg.compute, "backend": backend, "allow_cpu_fallback": True})
    rec = _read(Path(source) / "csv" / "candidate_recourses.csv", _KEYS + ["original", "proposed", "intervention", "target_class"],
                {"dataset": sorted(keys.dataset.unique()), "model": sorted(keys.model.unique()), "seed": lambda s: s.isin(sorted(keys.seed.unique())),
                 "generator": sorted(keys.generator.unique())})
    todo = keys.merge(rec, on=_KEYS, how="inner", validate="one_to_one")
    rows = []
    for (dataset, model_name, seed), g in todo.groupby(["dataset", "model", "seed"], sort=True):
        seed = int(seed)
        domain = get_domain(dataset)
        X, y = domain.sample(int(exp["samples_per_domain"]), numpy_rng(seed, dataset, "data"))
        split = stratified_five_way_split(y, dict(exp["split_proportions"]), seed=derived_seed(seed, dataset, "split"))
        model = make_model(model_name, seed).fit(X[split.predictor_train], y[split.predictor_train]).attach_runtime(runtime)
        oracle = SCMActionabilityOracle(domain.scm, model, domain.context, n_samples=int(exp.get("oracle_samples", 128)),
                                        success_threshold=float(exp.get("oracle_success_threshold", 0.8)))
        for r in g.itertuples(index=False):
            split_name, index = str(r.instance_id).split(":", 1)
            iv = {int(k): float(v) for k, v in json.loads(r.intervention).items()}
            hit, tried = False, 0
            for order in permutations(list(iv)):
                tried += 1
                cand = CandidateRecourse(np.asarray(json.loads(r.original), float), np.asarray(json.loads(r.proposed), float), int(r.target_class),
                                         r.generator, r.instance_id, intervention={k: iv[k] for k in order})
                o = oracle.evaluate(cand, numpy_rng(seed, split_name, r.generator, int(index), "oracle"))
                if o.success_probability == float(r.success_probability) and bool(o.actionable) == bool(r.actionable):
                    hit = True
                    break
            rows.append({**{k: getattr(r, k) for k in _KEYS}, "reproduced": hit, "orders_tried": tried})
    return pd.DataFrame(rows)


def reproduction_check(merged: pd.DataFrame, sizes: pd.DataFrame, replay: pd.DataFrame | None = None) -> dict:
    """Exact-replay check of the persisted 128-run label/score and 32-run IR.

    ``label_mismatches``/``s_max_abs_diff`` are computed on the candidates whose
    original noise assignment is recoverable from the persisted artifact (all
    candidates except multi-feature ones of ORDER_DEPENDENT_GENERATORS) and must
    be zero.  The order-ambiguous candidates are reported separately; with
    ``replay`` (from :func:`_replay_order_ambiguous`) the check also counts those
    that no insertion order reproduces (``order_ambiguous_unreproduced``, must be 0).
    """
    m = merged.merge(sizes, on=_KEYS, how="left", validate="one_to_one")
    if m["n_intervened"].isna().any():
        raise ValueError("MC reproduction check: candidates without a persisted intervention")
    ambiguous = (m["generator"].isin(ORDER_DEPENDENT_GENERATORS) & (m["n_intervened"] >= 2)).to_numpy()
    lab = m["label_128_rerun"].astype(bool).to_numpy() != m["actionable"].astype(bool).to_numpy()
    sdiff = (m["s_128_rerun"] - m["success_probability"]).abs().to_numpy()
    irdiff = (m["ir_32_rerun"] - m["implementation_robustness"]).abs().to_numpy()
    strict = ~ambiguous
    return {
        "candidates_checked": int(strict.sum()),
        "label_mismatches": int(lab[strict].sum()),
        "s_max_abs_diff": float(sdiff[strict].max()) if strict.any() else 0.0,
        "ir_max_abs_diff": float(irdiff.max()) if len(irdiff) else 0.0,
        "order_ambiguous_candidates": int(ambiguous.sum()),
        "order_ambiguous_s_differing": int((sdiff[ambiguous] > 1e-12).sum()),
        "order_ambiguous_label_mismatches": int(lab[ambiguous].sum()),
        "order_ambiguous_s_max_abs_diff": float(sdiff[ambiguous].max()) if ambiguous.any() else 0.0,
        **({} if replay is None else {
            "order_ambiguous_replayed": int(len(replay)),
            "order_ambiguous_unreproduced": int((~replay["reproduced"].astype(bool)).sum()) + int(ambiguous.sum()) - int(len(replay)),
        }),
    }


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
    sizes = _intervention_sizes(source, domains, models, seeds)
    amb = merged.merge(sizes, on=_KEYS, how="left", validate="one_to_one")
    amb = amb.loc[amb.generator.isin(ORDER_DEPENDENT_GENERATORS) & (amb.n_intervened >= 2), _KEYS + ["success_probability", "actionable"]]
    replay = _replay_order_ambiguous(source, config, backend, amb)
    replay.to_csv(out / "csv" / "mc_order_replay.csv", index=False)
    repro = reproduction_check(merged, sizes, replay)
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
