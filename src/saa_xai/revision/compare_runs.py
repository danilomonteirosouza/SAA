"""Compare two runs block-by-block (R1.12 pre/post-patch analysis and pilot reproducibility).

``compare_runs(old_root, new_root)`` aligns ``baseline_results.csv`` families
(dataset x model x seed x alpha x generator x method) present in both runs and
reports absolute differences of coverage, useful coverage, NARR, AURC, the
selected threshold and the certified bound; it also compares candidate-level
artifacts (evidence, labels, SAA test risk) and the statistical tests.  Comparing
a run with itself must give zero differences everywhere (tested).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, RunData, scope_of

FAMILY = ["dataset", "model", "seed", "alpha", "generator", "method"]
METRICS = ["coverage", "useful_coverage", "narr", "aurc", "threshold", "certified_upper_bound"]
PRE_PATCH_DOMAINS = ("credit_scm", "employment_scm", "administrative_scm", "education_scm", "housing_scm", "mobility_scm", "breast_cancer_real")


def _absdiff(a: pd.Series, b: pd.Series) -> pd.Series:
    a = a.astype(float); b = b.astype(float)
    both_nan = a.isna() & b.isna()
    d = (a - b).abs()
    d[both_nan] = 0.0
    d[a.isna() ^ b.isna()] = np.inf
    return d


def compare_baseline(old: RunData, new: RunData, *, domains=None, methods=None) -> pd.DataFrame:
    a = old.read("baseline_results.csv")
    b = new.read("baseline_results.csv")
    if domains is not None:
        a = a[a.dataset.isin(domains)]; b = b[b.dataset.isin(domains)]
    if methods is not None:
        a = a[a.method.isin(methods)]; b = b[b.method.isin(methods)]
    a, b = a.copy(), b.copy()
    for f in (a, b):
        f["alpha"] = f["alpha"].astype(float).round(6)
    m = a[FAMILY + METRICS].merge(b[FAMILY + METRICS], on=FAMILY, how="inner", suffixes=("_old", "_new"))
    for c in METRICS:
        m[f"absdiff_{c}"] = _absdiff(m[f"{c}_old"], m[f"{c}_new"])
    m["scope"] = m.dataset.map(scope_of)
    return m


def compare_candidates(old: RunData, new: RunData, *, domains=None) -> dict:
    out = {}
    for name, cols in (("actionability_evidence.csv", None), ("actionability_labels.csv", ["actionable", "success_probability", "valid_fraction", "mean_cost"])):
        a = old.read(name); b = new.read(name)
        if domains is not None:
            a = a[a.dataset.isin(domains)]; b = b[b.dataset.isin(domains)]
        value_cols = cols or [c for c in a.columns if c not in KEYS + ["domain_family", "oracle_kind"]]
        m = a[KEYS + value_cols].merge(b[KEYS + value_cols], on=KEYS, how="inner", suffixes=("_old", "_new"))
        diffs = {}
        for c in value_cols:
            if m[f"{c}_old"].dtype == object or m[f"{c}_new"].dtype == object:
                diffs[c] = float((m[f"{c}_old"].astype(str) != m[f"{c}_new"].astype(str)).sum())
            else:
                diffs[c] = float(_absdiff(m[f"{c}_old"], m[f"{c}_new"]).max()) if len(m) else 0.0
        out[name] = {"rows_old": len(a), "rows_new": len(b), "rows_matched": len(m), "max_abs_diff": diffs}
    return out


def compare_statistics(old: RunData, new: RunData) -> pd.DataFrame:
    a = old.read("statistical_tests.csv"); b = new.read("statistical_tests.csv")
    key = ["analysis_role", "alpha", "metric", "comparison"]
    a, b = a.copy(), b.copy()
    for f in (a, b):
        f["alpha"] = f["alpha"].astype(float).round(6)
    m = a.merge(b, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    for c in ("mean_delta", "p_value", "p_value_holm", "wins", "losses", "ties"):
        m[f"absdiff_{c}"] = _absdiff(m[f"{c}_old"], m[f"{c}_new"])
    return m


def summarize(diff: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scope, method), g in diff.groupby(["scope", "method"]):
        row = {"scope": scope, "method": method, "families": len(g)}
        for c in METRICS:
            d = g[f"absdiff_{c}"]
            row[f"max_absdiff_{c}"] = float(d.max()) if len(d) else 0.0
            row[f"n_diff_{c}"] = int((d > 1e-12).sum())
        rows.append(row)
    return pd.DataFrame(rows)
