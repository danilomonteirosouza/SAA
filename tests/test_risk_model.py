import numpy as np
from saa_xai.risk import ActionabilityRiskModel

def test_risk_model_probability_range():
    rng=np.random.default_rng(1); X=rng.normal(size=(100,6)); y=X[:,0]>0
    m=ActionabilityRiskModel(seed=1).fit(X,y); p=m.predict_failure_probability(X)
    assert p.shape==(100,) and np.all((p>=0)&(p<=1))

def test_constant_label_handled():
    X=np.zeros((5,2)); p=ActionabilityRiskModel().fit(X,np.ones(5,bool)).predict_failure_probability(X)
    assert np.allclose(p,0)


def test_risk_model_rejects_empty_training_sample():
    import pytest
    from saa_xai.risk import ActionabilityRiskModel
    with pytest.raises(ValueError): ActionabilityRiskModel().fit(np.empty((0,3)),np.empty((0,),dtype=bool))
