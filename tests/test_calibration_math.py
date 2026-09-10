import numpy as np
import pytest
from saa_xai.calibration import make_calibrator,brier_score,expected_calibration_error,logit
@pytest.mark.parametrize('name',['identity','platt','isotonic'])
def test_calibrator_range(name):
    p=np.linspace(.05,.95,40); y=(p>.5).astype(int); c=make_calibrator(name).fit(p,y); q=c.transform(p); assert np.all((q>=0)&(q<=1))
def test_brier_exact(): assert brier_score(np.array([0.,1.]),np.array([0,1]))==0
def test_ece_perfect(): assert expected_calibration_error(np.array([0.,1.]),np.array([0,1]),bins=2)==0
def test_logit_monotone(): assert np.all(np.diff(logit(np.array([.1,.2,.8])))>0)


def test_calibration_rejects_empty_and_invalid_inputs():
    import pytest
    from saa_xai.calibration import PlattCalibrator, IsotonicCalibrator, brier_score, expected_calibration_error
    for cal in (PlattCalibrator(), IsotonicCalibrator()):
        with pytest.raises(ValueError): cal.fit(np.array([]),np.array([],dtype=int))
    with pytest.raises(ValueError): brier_score(np.array([]),np.array([]))
    assert np.isnan(expected_calibration_error(np.array([]),np.array([])))
