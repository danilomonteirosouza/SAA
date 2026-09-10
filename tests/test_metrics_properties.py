import numpy as np,pytest
from saa_xai.metrics import selective_metrics,actionability_failure_reduction,actionability_aurc
@pytest.mark.parametrize('n',[1,2,5,10,100])
def test_release_all_coverage_one(n):
 a=np.ones(n,bool); m=selective_metrics(a,np.ones(n,bool)); assert m.actionability_coverage==1 and m.non_actionable_recommendation_rate==0
@pytest.mark.parametrize('n',[2,5,10,100])
def test_release_none_has_undefined_conditional_risk(n):
 a=np.zeros(n,bool); m=selective_metrics(a,np.zeros(n,bool)); assert m.actionability_coverage==0 and np.isnan(m.non_actionable_recommendation_rate)

def test_perfect_gate_failure_reduction_one():
 a=np.array([1,0,1,0],bool); r=a.copy(); assert actionability_failure_reduction(a,r)==1

def test_aurc_bounds():
 rng=np.random.default_rng(1); a=rng.integers(0,2,100).astype(bool); s=rng.random(100); v=actionability_aurc(s,a); assert 0<=v<=1
