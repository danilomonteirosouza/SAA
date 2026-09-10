from __future__ import annotations

import hashlib
import random
import numpy as np


def derived_seed(root_seed: int, *parts: object) -> int:
    material = "|".join([str(root_seed), *(str(part) for part in parts)]).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return value % (2**32 - 1)


def numpy_rng(root_seed: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng(derived_seed(root_seed, *parts))


def seed_python(root_seed: int) -> None:
    random.seed(root_seed)
    np.random.seed(root_seed)
