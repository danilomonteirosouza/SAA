"""Merge sharded runs of one configuration into a single output root.

Each shard is a normal ``saa-xai run`` restricted with ``--shard-*`` options
(same configuration, same scientific fingerprint, disjoint blocks).  Merging
concatenates every CSV family (header-checked, streamed), keeps one copy of the
run-level provenance tables, recomputes the original and post hoc statistical
families over the union and regenerates the reports.  Because every block uses
only randomness derived from (seed, dataset, model, ...) keys, the merged
result is identical to an unsharded execution of the same configuration.
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Iterable

import pandas as pd

from .artifacts import ArtifactStore
from .config import Config
from .inference import compute_run_statistics
from .reporting import generate_reports
from .safety import prepare_fresh_output_root, OUTPUT_SENTINEL

RUN_LEVEL_ONCE = {"published_baseline_status.csv", "protocol_power.csv"}
RECOMPUTED = {"statistical_tests.csv", "statistical_tests_posthoc.csv"}


def _read_fingerprint(root: Path) -> str | None:
    marker = root / OUTPUT_SENTINEL
    if not marker.is_file():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("scientific_fingerprint")
    except Exception:
        return None


def _block_keys(root: Path) -> set[tuple[str, str, int]]:
    path = root / "csv" / "runtime_metrics.csv"
    if not path.exists() or path.stat().st_size == 0:
        return set()
    frame = pd.read_csv(path, usecols=["dataset", "model", "seed"])
    return {(str(d), str(m), int(s)) for d, m, s in frame.itertuples(index=False, name=None)}


def merge_shards(config: Config, shard_roots: Iterable[str | Path], output_root: str | Path, *, require_complete: bool = True) -> dict:
    shards = [Path(p).resolve() for p in shard_roots]
    if not shards:
        raise ValueError("At least one shard root is required")
    fingerprint = config.scientific_fingerprint
    seen: dict[tuple[str, str, int], Path] = {}
    for root in shards:
        fp = _read_fingerprint(root)
        if fp != fingerprint:
            raise RuntimeError(f"Shard {root} has fingerprint {fp}, expected {fingerprint}")
        manifest = root / "manifests" / "run_manifest.json"
        if require_complete and not manifest.is_file():
            raise RuntimeError(f"Shard {root} has no run_manifest.json (incomplete run)")
        for key in _block_keys(root):
            if key in seen:
                raise RuntimeError(f"Block {key} appears in two shards: {seen[key]} and {root}")
            seen[key] = root
    exp = config.experiment
    expected = {(d, m, int(s)) for d in exp["domains"] for m in exp["models"] for s in exp["seeds"]}
    missing = sorted(expected - set(seen))
    if require_complete and missing:
        raise RuntimeError(f"Merged shards miss {len(missing)} configured blocks, e.g. {missing[:5]}")

    target = prepare_fresh_output_root(output_root, scientific_fingerprint=fingerprint)
    store = ArtifactStore(target)
    start = time.time()
    names = sorted({p.name for root in shards for p in (root / "csv").glob("*.csv")} - RECOMPUTED)
    for name in names:
        out_path = store.csv / name
        header: list[str] | None = None
        with out_path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            for index, root in enumerate(shards):
                src = root / "csv" / name
                if not src.exists() or src.stat().st_size == 0:
                    continue
                if name in RUN_LEVEL_ONCE and header is not None:
                    continue
                with src.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.reader(handle)
                    src_header = next(reader, None)
                    if src_header is None:
                        continue
                    if header is None:
                        header = src_header
                        writer.writerow(header)
                    position = None
                    if src_header != header:
                        if set(src_header) != set(header):
                            raise RuntimeError(f"{name}: incompatible headers between shards")
                        position = [src_header.index(c) for c in header]
                    for row in reader:
                        writer.writerow(row if position is None else [row[i] for i in position])
        if header is None:
            out_path.unlink(missing_ok=True)
    baseline = pd.read_csv(store.csv / "baseline_results.csv") if (store.csv / "baseline_results.csv").exists() else pd.DataFrame()
    status_path = store.csv / "published_baseline_status.csv"
    gate_methods = None
    if status_path.exists():
        status = pd.read_csv(status_path)
        gate_methods = status.loc[status["role"] == "gate_baseline", "name"].astype(str).tolist()
    statistical, posthoc = compute_run_statistics(
        baseline, primary_alpha=float(exp.get("primary_alpha", 0.05)), primary_metric=str(exp.get("primary_metric", "coverage")),
        primary_comparator=str(exp.get("primary_comparator", "")), original_methods=gate_methods,
    )
    store.write_frame("statistical_tests.csv", statistical)
    store.write_frame("statistical_tests_posthoc.csv", posthoc)
    logs = target / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for index, root in enumerate(shards):
        log_path = root / "logs" / "execution.log"
        if log_path.exists():
            shutil.copyfile(log_path, logs / f"shard_{index:02d}_{root.name}_execution.log")
    from .pipeline import PACKAGE_VERSION
    manifest = {
        "project": "Selective Actionability Assurance", "version": PACKAGE_VERSION, "profile": config.profile,
        "config": str(config.path), "scientific_fingerprint": fingerprint,
        "merged_from_shards": [str(p) for p in shards], "blocks": len(seen), "missing_blocks": len(missing),
        "merge_seconds": time.time() - start,
        "outputs": sorted(p.name for p in store.csv.glob("*.csv")),
    }
    reports = generate_reports(target)
    manifest["generated_reports"] = [str(p.relative_to(target)) for p in reports]
    store.write_manifest("run_manifest.json", manifest)
    return manifest
