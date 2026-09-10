import numpy as np,pytest
from saa_xai.recourse import RandomSearchRecourse,NearestPositiveRecourse,CoordinateRecourse
from saa_xai.recourse.adapters import ExternalRecourseAdapter
@pytest.mark.parametrize('gen',[RandomSearchRecourse(n_candidates=8),NearestPositiveRecourse(),CoordinateRecourse(max_steps=5)])
def test_internal_generator_shape(gen,domain,trained):
    X,y,s,m=trained; gen.fit(X[s.predictor_train],m.predict(X[s.predictor_train]),m,domain.context); x=X[s.test[0]]; c=gen.generate(x,model=m,context=domain.context,target_class=1,rng=np.random.default_rng(1),instance_id='x'); assert c.proposed.shape==x.shape
def test_external_adapter_contract(domain,trained):
    X,y,s,m=trained; a=ExternalRecourseAdapter('ext',lambda **kw: kw['x']); c=a.generate(X[0],model=m,context=domain.context,target_class=1,rng=np.random.default_rng(1),instance_id='i'); assert c.generator=='ext'

def test_reference_generators_do_not_crash_on_out_of_support_shift(domain, trained):
    from saa_xai.recourse import CAREReferenceRecourse, IndividualizedCausalOracleRecourse, CausalMOEAReferenceRecourse
    import numpy as np
    X,y,split,model=trained
    ref=X[split.predictor_train]; pred=model.predict(ref)
    x=X[split.test[0]].copy()
    # Force a mutable increasing feature beyond its action bound to mimic OOD stress.
    j=next(i for i,c in enumerate(domain.context.constraints) if c.mutable and c.direction=='increase')
    x[j]=domain.context.constraints[j].upper+1.0
    generators=[CAREReferenceRecourse(n_candidates=8,rounds=1),IndividualizedCausalOracleRecourse(domain.scm,n_candidates=8),CausalMOEAReferenceRecourse(domain.scm,population=8,generations=1)]
    for g in generators:
        g.fit(ref,pred,model,domain.context)
        c=g.generate(x,model=model,context=domain.context,target_class=1,rng=np.random.default_rng(2),instance_id='ood')
        assert c.original.shape==c.proposed.shape
