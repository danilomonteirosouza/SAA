import numpy as np
from saa_xai.oracle import SCMActionabilityOracle
from saa_xai.types import CandidateRecourse

def test_oracle_rejects_immutable_change(domain, trained):
    X,y,s,m=trained; x=X[s.test[0]].copy(); p=x.copy(); p[0]+=1
    c=CandidateRecourse(x,p,1,'t','i')
    o=SCMActionabilityOracle(domain.scm,m,domain.context,n_samples=20).evaluate(c,np.random.default_rng(1))
    assert not o.actionable and not o.legal

def test_oracle_probability_bounds(domain, trained):
    X,y,s,m=trained; x=X[s.test[0]].copy(); c=CandidateRecourse(x,x.copy(),1,'t','i')
    o=SCMActionabilityOracle(domain.scm,m,domain.context,n_samples=20).evaluate(c,np.random.default_rng(1))
    assert 0<=o.success_probability<=1 and 0<=o.valid_fraction<=1
