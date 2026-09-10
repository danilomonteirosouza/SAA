from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class PairedTestResult:
    n_blocks: int
    n_nonzero: int
    mean_delta: float
    median_delta: float
    statistic: float
    p_value: float
    wins: int
    losses: int
    ties: int


def aggregate_dataset_blocks(frame: pd.DataFrame, *, metric: str, method_col: str = "method", dataset_col: str = "dataset", aggregation: str = "mean") -> pd.DataFrame:
    required = {metric, method_col, dataset_col}
    if missing := required - set(frame.columns): raise ValueError(f"Missing columns: {sorted(missing)}")
    clean = frame[[dataset_col, method_col, metric]].dropna(subset=[metric])
    if aggregation == "mean": return clean.groupby([dataset_col, method_col], as_index=False)[metric].mean()
    if aggregation == "median": return clean.groupby([dataset_col, method_col], as_index=False)[metric].median()
    raise ValueError("aggregation must be mean or median")


def paired_dataset_test(frame: pd.DataFrame, *, metric: str, method_a: str, method_b: str, higher_is_better: bool, method_col: str = "method", dataset_col: str = "dataset") -> PairedTestResult:
    subset = frame[frame[method_col].isin([method_a, method_b])]
    pivot = subset.pivot(index=dataset_col, columns=method_col, values=metric).dropna()
    if method_a not in pivot or method_b not in pivot: raise ValueError("Both methods must be present")
    raw = pivot[method_a].to_numpy(float) - pivot[method_b].to_numpy(float); delta = raw if higher_is_better else -raw
    wins=int(np.sum(delta>1e-12)); losses=int(np.sum(delta<-1e-12)); ties=int(delta.size-wins-losses)
    nonzero=delta[~np.isclose(delta,0.0)]
    if nonzero.size==0: statistic,p_value=0.0,1.0
    else:
        test=wilcoxon(nonzero,zero_method="wilcox",alternative="greater",method="exact" if nonzero.size <= 25 else "auto")
        statistic,p_value=float(test.statistic),float(test.pvalue)
    return PairedTestResult(int(delta.size),int(nonzero.size),float(np.mean(delta)) if delta.size else np.nan,float(np.median(delta)) if delta.size else np.nan,statistic,p_value,wins,losses,ties)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p=np.asarray(p_values,float)
    if p.ndim!=1 or np.any((p<0)|(p>1)): raise ValueError("p_values must be a vector in [0,1]")
    order=np.argsort(p); out=np.empty_like(p); running=0.0; m=p.size
    for rank,idx in enumerate(order):
        value=min(1.0,(m-rank)*p[idx]); running=max(running,value); out[idx]=running
    return out


def minimum_attainable_one_sided_p(n_blocks: int) -> float:
    if n_blocks < 1: raise ValueError("n_blocks must be positive")
    return float(0.5 ** int(n_blocks))


def bootstrap_mean_ci(values: np.ndarray, *, confidence: float = 0.95, samples: int = 10000, seed: int = 0) -> tuple[float,float]:
    values=np.asarray(values,float)
    if values.ndim!=1 or values.size==0: raise ValueError("values must be a non-empty vector")
    if not 0.0<confidence<1.0: raise ValueError("confidence must lie in (0,1)")
    if samples<100: raise ValueError("samples must be >=100")
    rng=np.random.default_rng(seed); draws=rng.choice(values,size=(samples,values.size),replace=True).mean(axis=1); tail=(1-confidence)/2
    return float(np.quantile(draws,tail)),float(np.quantile(draws,1-tail))
