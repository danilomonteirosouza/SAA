"""Shared helpers for the revision analyses: context, aggregation, bootstrap, figure style."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PRIMARY, RunData, scope_of
from .keys import KeyStore

# Validated categorical slots (dataviz reference palette, light mode).
COLORS = {"SAA": "#257de0", "reachml_responsiveness_official": "#f47230", "sup__reachml_responsiveness_official": "#00b894",
          "predictive_uncertainty": "#6a4ce2", "other": "#666666"}
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#008a17", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"


@dataclass
class Ctx:
    run: RunData
    out: Path
    bootstrap: int = 2000
    seed: int = 20261201
    min_gate_accept: int = 20
    delta: float = 0.05
    threshold_points: int = 5
    oracle_samples: int = 128
    _scores: pd.DataFrame | None = field(default=None, repr=False)
    notes: list = field(default_factory=list)

    def __post_init__(self):
        self.out = Path(self.out)
        for sub in ("csv", "keys", "tables", "figures"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)

    def csv(self, name: str) -> Path:
        return self.out / "csv" / name

    def table(self, name: str) -> Path:
        return self.out / "tables" / name

    def figure(self, name: str) -> Path:
        return self.out / "figures" / name

    def keys(self, analysis: str) -> KeyStore:
        return KeyStore(analysis)

    def save_keys(self, store: KeyStore) -> None:
        store.write(self.out / "keys")

    def scores(self) -> pd.DataFrame:
        """Candidates (all splits) with evidence, labels and the calibrated SAA score ``saa``.

        Uses ``candidate_scores.csv`` (v0.4.0 runs) when present; otherwise the
        offline refit, whose fidelity is verified against the archived scores.
        """
        if self._scores is None:
            cand = self.run.candidates
            if self.run.has("candidate_scores.csv"):
                sc = self.run.read("candidate_scores.csv")
                drop = [c for c in ("domain_family", "oracle_kind") if c in sc]
                sc = sc.drop(columns=drop)
                merged = cand.merge(sc, on=["dataset", "model", "seed", "split", "generator", "instance_id"], how="left", validate="one_to_one", sort=False)
                self._scores = merged
                self.notes.append("SAA scores from candidate_scores.csv")
            else:
                from .refit import refit_all_blocks
                merged = refit_all_blocks(cand, out_col="saa", raw_col="saa_raw")
                self._scores = merged
                self.notes.append("SAA scores from offline refit (fidelity-checked)")
        return self._scores


def macro(frame: pd.DataFrame, value: str, by: list[str] | None = None) -> pd.DataFrame:
    """Domain-level mean, then equal-weight mean over domains (NaNs dropped)."""
    by = list(by or [])
    clean = frame.dropna(subset=[value])
    dom = clean.groupby(by + ["dataset"], dropna=False)[value].mean().reset_index()
    return dom.groupby(by, dropna=False)[value].mean().reset_index() if by else pd.DataFrame({value: [dom[value].mean()]})


def macro_value(frame: pd.DataFrame, value: str) -> float:
    clean = frame.dropna(subset=[value])
    if clean.empty:
        return float("nan")
    return float(clean.groupby("dataset")[value].mean().mean())


def cluster_bootstrap_macro(frame: pd.DataFrame, value: str, *, B: int = 2000, seed: int = 0, cluster: str = "seed") -> tuple[float, float, float]:
    """Macro mean with a percentile CI from resampling clusters (seeds) within each domain.

    Each resampled domain mean is the ratio of summed values to summed counts of
    the drawn clusters, so undefined (NaN) units are excluded consistently.
    """
    clean = frame.dropna(subset=[value])
    if clean.empty:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    domain_draws = []
    for _, d in clean.groupby("dataset"):
        g = d.groupby(cluster)[value].agg(["sum", "count"])
        s = g["sum"].to_numpy(float); c = g["count"].to_numpy(float)
        idx = rng.integers(0, len(s), size=(B, len(s)))
        domain_draws.append(s[idx].sum(axis=1) / c[idx].sum(axis=1))
    draws = np.mean(np.vstack(domain_draws), axis=0)
    point = macro_value(clean, value)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return point, float(lo), float(hi)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "lines.linewidth": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })
    return plt


def save_figure(fig, path: Path) -> list[Path]:
    path = Path(path)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    return [path, png]


def family_test_counts(run: RunData) -> pd.DataFrame:
    lab = run.labels
    test = lab[lab["split"] == "test"]
    return test.groupby(["dataset", "model", "seed", "generator"]).size().rename("n_test").reset_index()


def with_scope(frame: pd.DataFrame) -> pd.DataFrame:
    if "scope" not in frame:
        frame = frame.assign(scope=frame["dataset"].map(scope_of))
    return frame


def primary_only(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["dataset"].isin(PRIMARY)]
