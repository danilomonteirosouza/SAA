"""Run-level inferential summaries (domain-blocked paired Wilcoxon tests).

The *original* multiplicity family (v0.3.4) is reproduced exactly for
continuity: SAA versus each configured comparator for coverage, useful
coverage, NARR and AURC at every risk budget, with Holm adjustment over every
secondary row and one pre-specified confirmatory row.

v0.4.0 adds **post hoc** families declared after peer review (R1.3, R1.14,
C5).  They are written to a separate file, are always labelled
``analysis_role = posthoc`` and never modify the confirmatory endpoint:

* ``posthoc_reduced_vs_primary``: AURC counted once (it is alpha independent)
  plus coverage and useful coverage at the largest risk budget (m = 3, the
  largest family for which 6 domains can reach Holm p <= 0.05);
* ``posthoc_wide_vs_primary``: AURC once plus coverage, useful coverage and
  NARR at every non-primary budget;
* ``posthoc_supervised``, ``posthoc_reachml_aggregation`` and
  ``posthoc_signal_rules``: SAA versus the v0.4.0 comparators (AURC once and
  coverage at the largest budget), each with its own Holm family.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np
import pandas as pd

from .statistics import aggregate_dataset_blocks, holm_adjust, paired_dataset_test

METRICS: tuple[tuple[str, bool], ...] = (("coverage", True), ("useful_coverage", True), ("narr", False), ("aurc", False))
HIGHER_IS_BETTER = dict(METRICS)


def _primary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "analysis_scope" not in frame:
        return frame.iloc[0:0]
    return frame[frame["analysis_scope"] == "primary"]


def _test(primary: pd.DataFrame, *, alpha: float, metric: str, method: str) -> dict | None:
    alpha_frame = primary[np.isclose(primary["alpha"].astype(float), float(alpha))]
    alpha_frame = alpha_frame[alpha_frame["method"].isin(["SAA", method])]
    if alpha_frame.empty:
        return None
    grouped = aggregate_dataset_blocks(alpha_frame, metric=metric)
    try:
        result = paired_dataset_test(grouped, metric=metric, method_a="SAA", method_b=method, higher_is_better=HIGHER_IS_BETTER[metric])
    except (ValueError, KeyError):
        return None
    return {"alpha": float(alpha), "metric": metric, "comparison": f"SAA_vs_{method}", **asdict(result)}


def original_family(baseline_frame: pd.DataFrame, *, primary_alpha: float, primary_metric: str,
                    primary_comparator: str, original_methods: Iterable[str] | None) -> pd.DataFrame:
    """Exact v0.3.4 confirmatory + secondary Holm family (restricted to the configured comparators)."""
    rows: list[dict] = []
    primary = _primary(baseline_frame)
    allowed = None if original_methods is None else set(map(str, original_methods))
    if not primary.empty:
        for alpha in sorted(primary["alpha"].dropna().unique()):
            alpha_frame = primary[primary["alpha"] == alpha]
            for metric, higher in METRICS:
                grouped = aggregate_dataset_blocks(alpha_frame, metric=metric)
                formal = sorted(m for m in set(grouped["method"]) - {"SAA", "no_gate"} if not str(m).endswith("_diagnostic"))
                if allowed is not None:
                    formal = [m for m in formal if m in allowed]
                for method in formal:
                    try:
                        result = paired_dataset_test(grouped, metric=metric, method_a="SAA", method_b=method, higher_is_better=higher)
                    except ValueError:
                        continue
                    role = "confirmatory" if (np.isclose(alpha, primary_alpha) and metric == primary_metric and method == primary_comparator) else "secondary"
                    rows.append({"analysis_scope": "primary_synthetic_scm", "analysis_role": role, "alpha": alpha, "metric": metric, "comparison": f"SAA_vs_{method}", **asdict(result)})
        secondary = [i for i, r in enumerate(rows) if r["analysis_role"] == "secondary"]
        if secondary:
            adjusted = holm_adjust(np.asarray([rows[i]["p_value"] for i in secondary], float))
            for i, value in zip(secondary, adjusted):
                rows[i]["p_value_holm"] = float(value)
        for r in rows:
            if r["analysis_role"] == "confirmatory":
                r["p_value_holm"] = r["p_value"]
    columns = ["analysis_scope", "analysis_role", "alpha", "metric", "comparison", "n_blocks", "n_nonzero", "mean_delta", "median_delta", "statistic", "p_value", "wins", "losses", "ties", "p_value_holm"]
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def _family(primary: pd.DataFrame, name: str, specs: list[tuple[float, str, str]]) -> list[dict]:
    rows = []
    for alpha, metric, method in specs:
        result = _test(primary, alpha=alpha, metric=metric, method=method)
        if result is not None:
            rows.append({"analysis_scope": "primary_synthetic_scm", "analysis_role": "posthoc", "family": name, **result})
    if rows:
        adjusted = holm_adjust(np.asarray([r["p_value"] for r in rows], float))
        for r, value in zip(rows, adjusted):
            r["p_value_holm"] = float(value)
            r["family_size"] = len(rows)
    return rows


def posthoc_families(baseline_frame: pd.DataFrame, *, primary_alpha: float, primary_comparator: str) -> pd.DataFrame:
    primary = _primary(baseline_frame)
    columns = ["analysis_scope", "analysis_role", "family", "family_size", "alpha", "metric", "comparison", "n_blocks", "n_nonzero", "mean_delta", "median_delta", "statistic", "p_value", "wins", "losses", "ties", "p_value_holm"]
    if primary.empty:
        return pd.DataFrame(columns=columns)
    alphas = sorted(float(a) for a in primary["alpha"].dropna().unique())
    aurc_alpha = alphas[0]  # AURC is alpha independent: counted once.
    top = alphas[-1]
    methods = set(map(str, primary["method"].unique()))
    rows: list[dict] = []
    if primary_comparator in methods:
        rows += _family(primary, "posthoc_reduced_vs_primary", [
            (aurc_alpha, "aurc", primary_comparator), (top, "coverage", primary_comparator), (top, "useful_coverage", primary_comparator)])
        wide = [(aurc_alpha, "aurc", primary_comparator)]
        for a in alphas:
            if np.isclose(a, primary_alpha):
                continue
            wide += [(a, "coverage", primary_comparator), (a, "useful_coverage", primary_comparator), (a, "narr", primary_comparator)]
        rows += _family(primary, "posthoc_wide_vs_primary", wide)
    groups = {
        "posthoc_supervised": sorted(m for m in methods if m.startswith("sup__")),
        "posthoc_reachml_aggregation": sorted(m for m in methods if m.startswith("reachml_agg_")),
        "posthoc_signal_rules": sorted(m for m in methods if m in {"rule_if_ca_ir", "signals_mean_unsupervised"}),
    }
    for name, members in groups.items():
        specs = []
        for m in members:
            specs += [(aurc_alpha, "aurc", m), (top, "coverage", m)]
        rows += _family(primary, name, specs)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    return frame.reindex(columns=columns)


def compute_run_statistics(baseline_frame: pd.DataFrame, *, primary_alpha: float, primary_metric: str,
                           primary_comparator: str, original_methods: Iterable[str] | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    original = original_family(baseline_frame, primary_alpha=primary_alpha, primary_metric=primary_metric,
                               primary_comparator=primary_comparator, original_methods=original_methods)
    posthoc = posthoc_families(baseline_frame, primary_alpha=primary_alpha, primary_comparator=primary_comparator)
    return original, posthoc
