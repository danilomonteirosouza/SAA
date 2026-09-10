from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FiveWaySplit:
    predictor_train: np.ndarray
    assurance_train: np.ndarray
    risk_cal: np.ndarray
    gate_cal: np.ndarray
    test: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "predictor_train": self.predictor_train,
            "assurance_train": self.assurance_train,
            "risk_cal": self.risk_cal,
            "gate_cal": self.gate_cal,
            "test": self.test,
        }


def stratified_five_way_split(y: np.ndarray, proportions: dict[str, float], seed: int) -> FiveWaySplit:
    y = np.asarray(y, dtype=int)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    names = ["predictor_train", "assurance_train", "risk_cal", "gate_cal", "test"]
    if set(names) - set(proportions):
        raise ValueError("Missing split proportions")
    p = np.asarray([float(proportions[name]) for name in names], dtype=float)
    if np.any(p <= 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError("Split proportions must be positive and sum to 1")
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[int]] = {name: [] for name in names}
    for cls in np.unique(y):
        indices = np.flatnonzero(y == cls)
        rng.shuffle(indices)
        raw = p * indices.size
        counts = np.floor(raw).astype(int)
        remainder = indices.size - int(counts.sum())
        if remainder:
            order = np.argsort(-(raw - counts), kind="mergesort")
            for position in order[:remainder]:
                counts[position] += 1
        start = 0
        for name, count in zip(names, counts):
            buckets[name].extend(indices[start:start + int(count)].tolist())
            start += int(count)
    arrays = {}
    for name in names:
        arr = np.asarray(buckets[name], dtype=int)
        rng.shuffle(arr)
        arrays[name] = arr
    combined = np.concatenate([arrays[name] for name in names])
    if combined.size != y.size or np.unique(combined).size != y.size:
        raise RuntimeError("Split construction lost or duplicated instances")
    return FiveWaySplit(**arrays)
