import numpy as np
from saa_xai.risk_control import clopper_pearson_upper,certify_thresholds,fixed_threshold_grid,release_mask

def test_cp_edge_cases(): assert clopper_pearson_upper(1,1,.05)==1 and 0<clopper_pearson_upper(0,100,.05)<.1
def test_more_failures_increases_bound(): assert clopper_pearson_upper(2,100,.05)>clopper_pearson_upper(1,100,.05)
def test_certification_selects_max_coverage():
    s=np.linspace(0,1,200); f=np.zeros(200,int); t=np.array([.1,.3,.5]); c=certify_thresholds(s,f,t,alpha=.1,delta=.1,min_accept=5); assert c.threshold==.5
def test_release_none():
    s=np.arange(3.); f=np.ones(3,int); c=certify_thresholds(s,f,np.array([0.,1.]),alpha=.01,delta=.05); assert not release_mask(s,c).any()
def test_grid_fixed_unique():
    g=fixed_threshold_grid(np.array([0,0,1,1.]),points=10); assert np.all(np.diff(g)>0)

def test_fixed_threshold_grid_contains_universal_release_all_boundary():
    from saa_xai.risk_control import fixed_threshold_grid
    grid = fixed_threshold_grid(np.array([0.2, 4.0, 7.0]), points=3)
    assert np.isfinite(grid[-1]) and grid[-1] == np.finfo(float).max
    assert 7.0 in grid


def test_fixed_threshold_grid_rejects_nonfinite_scores():
    import pytest
    from saa_xai.risk_control import fixed_threshold_grid
    with pytest.raises(ValueError, match="finite"):
        fixed_threshold_grid(np.array([0.1, np.nan]))


def test_certification_rejects_nonfinite_scores_or_thresholds():
    import pytest
    from saa_xai.risk_control import certify_thresholds
    with pytest.raises(ValueError): certify_thresholds(np.array([0.1,np.nan]),np.array([0,1]),np.array([0.2]),alpha=.5,delta=.05)
    with pytest.raises(ValueError): certify_thresholds(np.array([0.1,0.2]),np.array([0,1]),np.array([np.inf]),alpha=.5,delta=.05)
