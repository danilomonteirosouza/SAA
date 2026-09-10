import numpy as np
from saa_xai.rng import derived_seed,numpy_rng
def test_seed_isolation(): assert derived_seed(1,'a')!=derived_seed(1,'b')
def test_rng_reproducible(): assert np.array_equal(numpy_rng(1,'x').normal(size=10),numpy_rng(1,'x').normal(size=10))
