import numpy as np
from saa_xai.evidence import PlausibilityModel, build_evidence, cost_affordability_score
from saa_xai.types import CandidateRecourse

def test_evidence_all_unit_interval(domain, trained):
    X,y,s,m=trained; x=X[s.test[0]]; c=CandidateRecourse(x,x.copy(),1,'t','i'); p=PlausibilityModel().fit(X[s.predictor_train])
    e=build_evidence(c,model=m,context=domain.context,scm=domain.scm,plausibility=p,rng=np.random.default_rng(1),robustness_samples=8)
    assert np.all((e.as_array()>=0)&(e.as_array()<=1))

def test_cost_score_decreases_with_cost(domain, trained):
    X,y,s,m=trained; x=X[s.test[0]].copy(); a=CandidateRecourse(x,x.copy(),1,'t','a'); p=x.copy(); p[2]=min(domain.context.constraints[2].upper,x[2]+1); b=CandidateRecourse(x,p,1,'t','b')
    assert cost_affordability_score(a,domain.context)>=cost_affordability_score(b,domain.context)

def test_plausibility_is_invariant_to_feature_unit_rescaling():
    from saa_xai.evidence import PlausibilityModel
    rng=np.random.default_rng(12)
    X=rng.normal(size=(100,3))
    q=np.array([0.2,-0.1,0.7])
    a=PlausibilityModel(n_neighbors=7).fit(X).score(q)
    scale=np.array([1.0,1000.0,0.01])
    b=PlausibilityModel(n_neighbors=7).fit(X*scale).score(q*scale)
    assert np.isclose(a,b,rtol=1e-10,atol=1e-12)

def test_causal_robustness_counts_invalid_states_as_failures():
    import numpy as np
    from saa_xai.scm import LinearGaussianSCM
    from saa_xai.types import ActionContext, FeatureConstraint, CandidateRecourse
    from saa_xai.evidence import implementation_robustness_score
    class AlwaysTarget:
        def predict(self,X): return np.ones(len(X),dtype=int)
    scm=LinearGaussianSCM(np.zeros((1,1)),np.zeros(1),np.ones(1),np.array([-1.0]),np.array([1.0]))
    ctx=ActionContext((FeatureConstraint('x',-1,1,True,'any',None,1.0),),budget=2.0,execution_noise_scale=10.0)
    c=CandidateRecourse(np.array([0.0]),np.array([0.9]),1,'g','i',intervention={0:0.9})
    score=implementation_robustness_score(c,AlwaysTarget(),ctx,np.random.default_rng(4),n_samples=1000,scm=scm)
    assert 0.0 < score < 0.6
