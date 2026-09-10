import numpy as np, pytest
from saa_xai.domains import primary_inference_domains,get_domain
@pytest.mark.parametrize('name',primary_inference_domains())
def test_scm_no_intervention_reconstructs_observation(name):
    d=get_domain(name); X,_=d.sample(20,np.random.default_rng(1));
    for x in X[:10]: assert np.allclose(d.scm.counterfactual(x,{}),x,atol=1e-10)
@pytest.mark.parametrize('name',primary_inference_domains())
def test_scm_abduction_exact(name):
    d=get_domain(name); X,U=d.scm.sample(20,np.random.default_rng(3));
    for x,u in zip(X,U): assert np.allclose(d.scm.infer_exogenous(x),u,atol=1e-10)
@pytest.mark.parametrize('name',primary_inference_domains())
def test_scm_intervention_fixes_node(name):
    d=get_domain(name); X,_=d.sample(3,np.random.default_rng(2)); x=X[0]; cf=d.scm.counterfactual(x,{2:1.234}); assert cf[2]==pytest.approx(1.234)


def test_counterfactual_batch_matches_scalar(domain):
    import numpy as np
    scm=domain.scm
    x,_=domain.sample(1,np.random.default_rng(123)); x=x[0]
    intervention={1: float(np.clip(x[1]+0.2, scm.lower[1], scm.upper[1]))}
    noise=np.random.default_rng(9).normal(0,0.01,size=(17,scm.dimension))
    batch=scm.counterfactual_batch(x,intervention,execution_noise=noise)
    scalar=np.vstack([scm.counterfactual(x,intervention,execution_noise=row) for row in noise])
    assert np.allclose(batch,scalar,atol=1e-12,rtol=1e-12)
    assert np.array_equal(scm.is_valid_batch(batch),np.asarray([scm.is_valid(row) for row in batch]))


def test_counterfactual_batch_zero_rows(domain):
    import numpy as np
    scm=domain.scm; x,_=domain.sample(1,np.random.default_rng(4)); x=x[0]
    out=scm.counterfactual_batch(x,{},execution_noise=np.empty((0,scm.dimension)))
    assert out.shape==(0,scm.dimension)
