import numpy as np
from saa_xai.metrics import selective_metrics,actionability_aurc,risk_coverage_curve

def test_metrics_exact():
    m=selective_metrics(np.array([1,0,1,0],bool),np.array([1,1,0,0],bool)); assert m.non_actionable_recommendation_rate==.5 and m.actionability_coverage==.5 and m.useful_recourse_coverage==.25
def test_aurc_perfect_order(): assert actionability_aurc(np.array([0,0.1,1,1.1]),np.array([1,1,0,0],bool))<actionability_aurc(np.array([1,1.1,0,0.1]),np.array([1,1,0,0],bool))
def test_curve_ends_one(): assert risk_coverage_curve(np.array([.1,.2]),np.array([1,0],bool))[0][-1]==1


def test_aurc_closed_form_extrema():
    scores=np.array([0.3,0.1,0.2,0.4])
    assert actionability_aurc(scores,np.ones(4,bool)) == 0.0
    assert actionability_aurc(scores,np.zeros(4,bool)) == 1.0

def test_risk_coverage_ties_are_atomic_threshold_groups():
    coverage,risk=risk_coverage_curve(np.array([0.1,0.1,0.2,0.2]),np.array([1,0,1,0],bool))
    assert np.allclose(coverage,[0.0,0.5,1.0])
    assert np.allclose(risk,[0.0,0.5,0.5])

def test_aurc_all_tied_equals_full_set_risk():
    scores=np.ones(4)
    actionable=np.array([1,1,0,0],bool)
    assert actionability_aurc(scores,actionable) == 0.5
