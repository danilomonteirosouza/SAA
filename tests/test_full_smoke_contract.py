from pathlib import Path
import pytest
import pandas as pd
import yaml
from saa_xai.audit import audit_project
from saa_xai.cli import main

@pytest.mark.integration
def test_full_smoke_exercises_protocol_contract(tmp_path):
    """Run FULL-smoke inside its own isolated integration-test interpreter."""
    root=Path(__file__).resolve().parents[1]
    raw=yaml.safe_load((root/'configs/full_smoke.yaml').read_text())
    raw['output']['root']=str(tmp_path/'out')
    p=tmp_path/'full_smoke.yaml'; p.write_text(yaml.safe_dump(raw))
    assert main(['run','--config',str(p)])==0
    out=tmp_path/'out'; report=audit_project(root,out); assert report['status']=='PASS'
    cert=pd.read_csv(out/'csv/certification_results.csv')
    assert set(cert.certification_unit)=={'original_instance_within_generator'}
    assert set(cert.confidence_scope)=={'within_generator_alpha_threshold_family'}
    assert set(cert.threshold_source)=={'generator_specific_risk_cal'}
    assert cert[cert.method=='SAA'].groupby(['dataset','generator']).total.nunique().max()==1
    shift=pd.read_csv(out/'csv/shift_results.csv'); assert set(shift.certificate_transfer)=={'not_guaranteed_under_shift'}
    expected={'SAA','cost','reachable_set_verification_adapted_iclr2024','feature_responsiveness_adapted_iclr2025'}
    assert expected.issubset(set(shift.method))
    curves=pd.read_csv(out/'csv/risk_coverage.csv'); assert expected.issubset(set(curves.method))
    subgroup=pd.read_csv(out/'csv/subgroup_results.csv'); assert expected.issubset(set(subgroup.method))
    assert set(subgroup.stratum_definition)=={'first_feature_median_diagnostic'}
    abl=pd.read_csv(out/'csv/ablation_results.csv'); assert 'SAA_full' in set(abl.ablation)
    stats=pd.read_csv(out/'csv/statistical_tests.csv'); assert int((stats.analysis_role=='confirmatory').sum())==1
    candidates=pd.read_csv(out/'csv/candidate_recourses.csv'); assert {'state_delta','action_delta','intervention'}.issubset(candidates.columns)
    for csv_path in (out/'csv').glob('*.csv'): pd.read_csv(csv_path)
