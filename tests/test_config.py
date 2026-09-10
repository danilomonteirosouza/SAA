from pathlib import Path
import yaml,pytest
from saa_xai.config import load_config

def test_demo_and_full_configs_valid():
 root=Path(__file__).resolve().parents[1]; assert load_config(root/'configs/demo.yaml').profile=='demo'; assert load_config(root/'configs/full.yaml').profile=='full'

def test_invalid_split_rejected(tmp_path):
 root=Path(__file__).resolve().parents[1]; raw=yaml.safe_load((root/'configs/demo.yaml').read_text()); raw['experiment']['split_proportions']['test']=.2; p=tmp_path/'x.yaml'; p.write_text(yaml.safe_dump(raw));
 with pytest.raises(ValueError): load_config(p)

def test_config_rejects_primary_comparator_not_in_baselines(tmp_path):
 import yaml
 from pathlib import Path
 from saa_xai.config import load_config
 root=Path(__file__).resolve().parents[1]; raw=yaml.safe_load((root/'configs/full.yaml').read_text())
 raw['experiment']['primary_comparator']='missing'; p=tmp_path/'bad.yaml'; p.write_text(yaml.safe_dump(raw))
 import pytest
 with pytest.raises(ValueError,match='primary_comparator'): load_config(p)

def test_config_rejects_duplicate_seeds(tmp_path):
 import yaml
 from pathlib import Path
 from saa_xai.config import load_config
 root=Path(__file__).resolve().parents[1]; raw=yaml.safe_load((root/'configs/demo.yaml').read_text()); raw['experiment']['seeds']=[1,1]
 p=tmp_path/'bad2.yaml'; p.write_text(yaml.safe_dump(raw))
 import pytest
 with pytest.raises(ValueError,match='Seeds must be unique'): load_config(p)
