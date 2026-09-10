
def test_primary_synthetic_factual_samples_respect_declared_support():
    import numpy as np
    from saa_xai.domains import primary_inference_domains, get_domain
    for name in primary_inference_domains():
        d=get_domain(name); X,_=d.sample(5000,np.random.default_rng(123))
        assert np.all(X>=d.scm.lower) and np.all(X<=d.scm.upper)
