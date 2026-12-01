from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from saa_xai.audit import audit_project
from saa_xai.baselines import FeatureResponsivenessScorer, ReachableSetVerificationScorer
from saa_xai.config import load_config
from saa_xai.domains import get_domain, primary_inference_domains
from saa_xai.metrics import actionability_failure_reduction, selective_metrics
from saa_xai.recourse.official_adapters import OfficialPaperRecourseAdapter
from saa_xai.statistics import holm_adjust, minimum_attainable_one_sided_p
from saa_xai.types import CandidateRecourse


def test_zero_release_is_not_reported_as_zero_risk_or_perfect_reduction():
    actionable=np.array([True,False,True],bool); release=np.zeros(3,bool)
    m=selective_metrics(actionable,release)
    assert np.isnan(m.non_actionable_recommendation_rate)
    assert np.isnan(actionability_failure_reduction(actionable,release))


def test_full_protocol_has_six_primary_blocks_and_real_arm():
    root=Path(__file__).resolve().parents[1]; cfg=load_config(root/'configs/full.yaml'); exp=cfg.experiment
    assert len(exp['primary_inference_domains']) >= 6
    assert set(exp['primary_inference_domains']).issubset(primary_inference_domains())
    assert any(name.endswith('_real') for name in exp['domains'])
    assert minimum_attainable_one_sided_p(len(exp['primary_inference_domains'])) < .05


def test_empirical_sampling_does_not_bootstrap_across_splits():
    d=get_domain('iris_real'); X,y=d.sample(10000,np.random.default_rng(4))
    assert len(X) == len(d.X)
    assert np.unique(X,axis=0).shape[0] == X.shape[0]


def test_empirical_proxy_can_be_refit_from_reference_train_only():
    d=get_domain('breast_cancer_real'); X,_=d.sample(200,np.random.default_rng(4))
    a=d.for_reference_data(X[:80]); b=d.for_reference_data(X[80:160])
    assert not np.allclose(a.scm.intercept,b.scm.intercept)


def test_published_gate_adaptations_are_candidate_support_specific(domain, trained):
    X,y,s,m=trained
    idx=next(int(i) for i in s.test if int(m.predict(X[int(i)].reshape(1,-1))[0])==0)
    c=CandidateRecourse(X[idx],X[idx].copy(),1,'t','x')
    frs=FeatureResponsivenessScorer(n_samples=5).score([c],model=m,context=domain.context,rng=np.random.default_rng(1))
    ver=ReachableSetVerificationScorer(max_states=20,max_points_per_feature=3).score([c],model=m,context=domain.context,rng=np.random.default_rng(1))
    assert frs[0] == 1.0
    assert ver[0] == 1.0


def test_official_adapter_refuses_missing_immutable_revision():
    with pytest.raises(ValueError):
        OfficialPaperRecourseAdapter('icarma',lambda **k:k['x'],{'paper':'x','repository':'y','revision':''})


def test_holm_adjust_monotone_in_sorted_order():
    p=np.array([.04,.001,.02,.5]); a=holm_adjust(p); order=np.argsort(p)
    assert np.all(np.diff(a[order]) >= -1e-15)
    assert np.all(a >= p)


def test_semantic_audit_not_file_existence_only():
    root=Path(__file__).resolve().parents[1]
    result=audit_project(root)
    ids={r['requirement_id'] for r in result['requirements']}
    assert {'R003','R005','R011','R014','R021','R024'}.issubset(ids)
    assert result['status']=='PASS'

def test_assurance_model_fit_is_outside_alpha_loop():
    from pathlib import Path
    source=(Path(__file__).resolve().parents[1]/'src/saa_xai/pipeline.py').read_text()
    fit_pos=source.index('risk_model, calibrator, columns, calibration_metrics = _fit_risk_and_calibrator(')
    alpha_pos=source.index('for alpha in alphas:')
    assert fit_pos < alpha_pos
    assert 'derived_seed(seed, alpha, "risk")' not in source


def test_empirical_raw_domain_has_no_full_sample_structural_proxy():
    d=get_domain('breast_cancer_real')
    assert d.scm is None
    assert d.context is None
    assert d.shift_scale is None
    X,_=d.sample(120,np.random.default_rng(31))
    fitted=d.for_reference_data(X[:60])
    assert fitted.scm is not None and fitted.context is not None and fitted.shift_scale is not None


def test_diabetes_stress_target_uses_fixed_prespecified_cutpoint():
    from sklearn.datasets import load_diabetes
    d=get_domain('diabetes_binarized_real')
    raw=load_diabetes()
    assert np.array_equal(d.y,(raw.target >= 140.0).astype(int))


def test_demo_is_minimal_hardware_profile():
    root=Path(__file__).resolve().parents[1]
    raw=yaml.safe_load((root/'configs/demo.yaml').read_text())
    exp=raw['experiment']
    assert raw['profile']=='demo'
    assert raw['compute']['backend']=='cpu'
    assert len(exp['domains'])==1
    assert len(exp['models'])==1
    assert len(exp['seeds'])==1
    assert len(exp['generators'])==1
    assert len(exp['baseline_methods'])==1
    assert exp['cross_generator'] is False
    assert exp['shift_magnitudes']==[]
    assert int(exp['max_recourse_instances_per_split']) <= 5
    assert int(exp['oracle_samples']) <= 12
    assert int(exp['robustness_samples']) <= 4


def test_code_ocean_demo_matches_demo_science_except_output():
    root=Path(__file__).resolve().parents[1]
    demo=load_config(root/'configs/demo.yaml')
    co=load_config(root/'configs/code_ocean_demo.yaml')
    assert co.output_root.as_posix()=='/results/saa_demo'
    assert co.scientific_fingerprint==demo.scientific_fingerprint
    assert (root/'code_ocean/run_demo.sh').is_file()
    assert (root/'code_ocean/run_full.sh').is_file()
