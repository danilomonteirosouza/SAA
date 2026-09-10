import numpy as np
import pytest
from saa_xai.domains import get_domain
from saa_xai.models import make_model
from saa_xai.splits import stratified_five_way_split

@pytest.fixture
def domain():
    return get_domain('credit_scm')

@pytest.fixture
def trained(domain):
    rng=np.random.default_rng(1); X,y=domain.sample(700,rng)
    split=stratified_five_way_split(y, {'predictor_train':.4,'assurance_train':.2,'risk_cal':.15,'gate_cal':.15,'test':.1}, 2)
    model=make_model('logistic',1).fit(X[split.predictor_train],y[split.predictor_train])
    return X,y,split,model
