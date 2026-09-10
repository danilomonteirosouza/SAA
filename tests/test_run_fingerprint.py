from pathlib import Path
import yaml
import pytest
from saa_xai.config import load_config
from saa_xai.pipeline import run_experiment


def _cfg(root:Path,out:Path,seed:int=11):
    raw=yaml.safe_load((root/'configs/demo.yaml').read_text())
    raw['output']['root']=str(out)
    raw['experiment']['max_recourse_instances_per_split']=3
    raw['experiment']['seeds']=[seed]
    raw['experiment']['generators']=['coordinate']
    raw['experiment']['baseline_methods']=['cost']
    p=out.parent/f'cfg_{seed}.yaml'; p.write_text(yaml.safe_dump(raw)); return load_config(p)


def test_scientific_fingerprint_ignores_only_output_location(tmp_path):
    root=Path(__file__).resolve().parents[1]
    a=_cfg(root,tmp_path/'a',11); b=_cfg(root,tmp_path/'b',11); c=_cfg(root,tmp_path/'c',12)
    assert a.scientific_fingerprint==b.scientific_fingerprint
    assert a.scientific_fingerprint!=c.scientific_fingerprint


def test_resume_refuses_mismatched_scientific_configuration(tmp_path):
    root=Path(__file__).resolve().parents[1]; out=tmp_path/'out'
    a=_cfg(root,out,11); run_experiment(a)
    b=_cfg(root,out,12)
    with pytest.raises(RuntimeError,match='fingerprint'):
        run_experiment(b,resume=True)


def test_fresh_run_removes_stale_files(tmp_path):
    root=Path(__file__).resolve().parents[1]; out=tmp_path/'out'
    cfg=_cfg(root,out,11); run_experiment(cfg)
    stale=out/'stale.txt'; stale.write_text('old')
    run_experiment(cfg,resume=False)
    assert not stale.exists()
