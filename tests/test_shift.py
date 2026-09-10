import numpy as np
from saa_xai.shift import generate_covariate_shift
def test_shift_changes_mean(domain):
    a,_=generate_covariate_shift(domain,2000,np.random.default_rng(1),0); b,_=generate_covariate_shift(domain,2000,np.random.default_rng(1),.5); assert b.mean()>a.mean()

def test_empirical_shift_is_scale_aware_and_can_use_held_out_rows_only():
    from saa_xai.domains import get_domain
    d=get_domain('breast_cancer_real')
    X,_=d.sample(180,np.random.default_rng(1))
    ref=d.for_reference_data(X[:80])
    held=X[120:140]
    shifted=ref.shift_existing(held,0.25)
    assert shifted.shape==held.shape
    assert not np.shares_memory(shifted,held)
    mutable=np.array([c.mutable for c in ref.context.constraints])
    expected=0.25*ref.shift_scale[mutable]
    # Ignore clipped coordinates; every non-clipped difference equals scale-aware shift.
    raw=held[:,mutable]+expected
    clipped=np.clip(raw,ref.scm.lower[mutable],ref.scm.upper[mutable])
    assert np.allclose(shifted[:,mutable],clipped)
    assert np.allclose(shifted[:,~mutable],held[:,~mutable])
