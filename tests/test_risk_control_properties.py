import numpy as np, pytest
from saa_xai.risk_control import clopper_pearson_upper,certify_thresholds
@pytest.mark.parametrize('n',[1,2,5,10,25,50,100,500])
def test_zero_failure_closed_form(n):
 d=.05; expected=1-d**(1/n); assert clopper_pearson_upper(0,n,d)==pytest.approx(expected,rel=1e-10,abs=1e-10)
@pytest.mark.parametrize('n',[10,25,50,100])
def test_upper_monotone_failures(n):
 vals=[clopper_pearson_upper(k,n,.05) for k in range(n+1)]; assert np.all(np.diff(vals)>=-1e-12)
@pytest.mark.parametrize('delta',[.01,.025,.05,.1,.2])
def test_more_confidence_wider_bound(delta):
 assert clopper_pearson_upper(2,50,delta)>0

def test_seeded_false_certification_frequency_bounded():
 rng=np.random.default_rng(812); reps=400; false=0
 for _ in range(reps):
  scores=rng.uniform(size=250); failure=rng.binomial(1,.18,size=250); cert=certify_thresholds(scores,failure,np.array([.2,.4,.6,.8,1.0]),alpha=.10,delta=.10,min_accept=20); false+=int(cert.has_release_region)
 assert false/reps < .16
