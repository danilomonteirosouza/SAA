from pathlib import Path
import pytest
import yaml
from saa_xai.cli import main

@pytest.mark.integration
def test_demo_pipeline(tmp_path):
    """Exercise DEMO inside this isolated integration-test interpreter."""
    root=Path(__file__).resolve().parents[1]
    raw=yaml.safe_load((root/'configs/demo.yaml').read_text())
    raw['output']['root']=str(tmp_path/'out')
    raw['experiment']['samples_per_domain']=350
    raw['experiment']['max_recourse_instances_per_split']=12
    raw['experiment']['oracle_samples']=20
    raw['experiment']['robustness_samples']=8
    raw['experiment']['generator_settings']['random_candidates']=12
    p=tmp_path/'c.yaml'; p.write_text(yaml.safe_dump(raw))
    assert main(['run','--config',str(p)])==0
    assert (tmp_path/'out'/'csv'/'baseline_results.csv').exists()
