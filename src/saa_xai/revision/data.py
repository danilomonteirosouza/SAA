"""Read-only access to run artifacts with memory-conscious loading."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..domains import primary_inference_domains
from ..types import EvidenceVector

EVIDENCE = list(EvidenceVector.names())
SIGNAL_SHORT = {"individual_feasibility": "IF", "causal_consistency": "CC", "plausibility": "PL",
                "nominal_effectiveness": "NE", "cost_affordability": "CA", "implementation_robustness": "IR"}
KEYS = ["dataset", "model", "seed", "split", "generator", "instance_id"]
PRIMARY = tuple(primary_inference_domains())
ALPHAS = (0.05, 0.075, 0.1, 0.15)
GENERATOR_SHORT = {
    "care_reference": "Care", "individualized_causal_oracle": "CausalOracle",
    "icarma_objective_reproduction_2026": "Icarma", "causal_moea_reference": "Moea",
    "face_reference": "Face", "nearest_positive": "Nearest",
}
GENERATOR_LABEL = {
    "care_reference": "CARE-style", "individualized_causal_oracle": "Causal oracle",
    "icarma_objective_reproduction_2026": "iCARMA repr.", "causal_moea_reference": "Causal MOEA",
    "face_reference": "FACE-style", "nearest_positive": "Nearest-positive",
}
METHOD_LABEL = {
    "SAA": "SAA-XAI", "reachml_responsiveness_official": "ReachML-based resp.",
    "predictive_uncertainty": "Predictive uncertainty", "execution_robustness_control": "Execution robustness",
    "feature_responsiveness_adapted_iclr2025": "Feature responsiveness", "reachable_set_verification_adapted_iclr2024": "Reachable-set verif.",
    "candidate_verification_control": "Candidate verif.", "random": "Random score", "cost": "Cost", "distance": "Distance",
    "rule_if_ca_ir": "Rule IF$\\wedge$CA$\\wedge$IR", "signals_mean_unsupervised": "Mean of signals",
    "sup__all_comparators": "Sup.: all comparators", "sup__saa_plus_all": "Sup.: 6 signals + comparators",
}
ORIGINAL_COMPARATORS = (
    "predictive_uncertainty", "execution_robustness_control", "reachml_responsiveness_official",
    "feature_responsiveness_adapted_iclr2025", "reachable_set_verification_adapted_iclr2024",
    "candidate_verification_control", "random", "cost", "distance",
)


MODEL_LABEL = {"logistic": "Logistic regression", "random_forest": "Random forest", "hist_gb": "Histogram gradient boosting"}


def domain_display(name: str) -> str:
    """Display name of a domain: "credit_scm" -> "Credit", "breast_cancer_binarized_real" -> "Breast Cancer*" (* = proxy)."""
    s = name.replace("_scm", "").replace("_binarized_real", "*").replace("_real", "*").replace("_", " ")
    return " ".join(w[:1].upper() + w[1:] for w in s.split(" "))


def method_label(name: str) -> str:
    if name in METHOD_LABEL:
        return METHOD_LABEL[name]
    if name.startswith("sup__"):
        return "Sup.: " + method_label(name[5:])
    if name.startswith("reachml_agg_"):
        return "ReachML " + name[len("reachml_agg_"):]
    return name.replace("_", " ")


def scope_of(dataset: str) -> str:
    return "Primary" if str(dataset) in PRIMARY else "Proxy"


def _read(path: Path, usecols: Iterable[str] | None = None, filters: dict | None = None, chunksize: int = 500_000) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(usecols or []))
    header = pd.read_csv(path, nrows=0).columns.tolist()
    cols = None if usecols is None else [c for c in usecols if c in header]
    if not filters:
        return pd.read_csv(path, usecols=cols, low_memory=False)
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False):
        mask = np.ones(len(chunk), dtype=bool)
        for col, allowed in filters.items():
            if col not in chunk:
                continue
            if callable(allowed):
                mask &= np.asarray(allowed(chunk[col]), dtype=bool)
            else:
                mask &= chunk[col].isin(list(allowed)).to_numpy()
        if mask.any():
            parts.append(chunk.loc[mask])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols or header)


@dataclass
class RunData:
    """Lazy read-only view of one run root."""

    root: Path
    _cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.root = Path(self.root)
        if not (self.root / "csv").is_dir():
            raise FileNotFoundError(f"No csv/ directory under {self.root}")

    def path(self, name: str) -> Path:
        return self.root / "csv" / name

    def has(self, name: str) -> bool:
        p = self.path(name)
        return p.exists() and p.stat().st_size > 0

    def read(self, name: str, usecols=None, filters=None) -> pd.DataFrame:
        key = (name, tuple(usecols) if usecols else None, repr(sorted((k, str(v)) for k, v in (filters or {}).items())))
        if key not in self._cache:
            self._cache[key] = _read(self.path(name), usecols, filters)
        return self._cache[key]

    @cached_property
    def baseline(self) -> pd.DataFrame:
        frame = self.read("baseline_results.csv")
        frame["scope"] = frame["dataset"].map(scope_of)
        return frame

    @cached_property
    def labels(self) -> pd.DataFrame:
        cols = KEYS + ["actionable", "success_probability", "legal", "within_budget", "valid_fraction", "mean_cost"]
        frame = self.read("actionability_labels.csv", usecols=cols)
        for c in ("actionable", "legal", "within_budget"):
            frame[c] = frame[c].astype(str).str.lower().eq("true")
        return frame

    @cached_property
    def evidence(self) -> pd.DataFrame:
        return self.read("actionability_evidence.csv", usecols=KEYS + EVIDENCE)

    @cached_property
    def candidates(self) -> pd.DataFrame:
        """Evidence + labels joined on the candidate key (all splits), in persisted order."""
        ev = self.evidence
        lab = self.labels
        merged = ev.merge(lab, on=KEYS, how="inner", validate="one_to_one", sort=False)
        if len(merged) != len(ev):
            raise RuntimeError("Evidence and labels do not align one-to-one")
        merged["scope"] = merged["dataset"].map(scope_of)
        return merged

    def drop(self, *names: str) -> None:
        for n in names:
            self.__dict__.pop(n, None)
        self._cache.clear()
