from __future__ import annotations

import numpy as np
from .domains import SyntheticDomain


def generate_covariate_shift(domain: SyntheticDomain, n: int, rng: np.random.Generator, magnitude: float) -> tuple[np.ndarray, np.ndarray]:
    if magnitude < 0:
        raise ValueError("magnitude must be nonnegative")
    return domain.sample(n, rng, shift=float(magnitude))
