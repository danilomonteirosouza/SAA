from pathlib import Path
import pandas as pd,yaml
from saa_xai.config import load_config
from saa_xai.pipeline import run_experiment

def test_resume_preserves_completed_outputs(tmp_path):
    root=Path(__file__).resolve().parents[1]; raw=yaml.safe_load((root/'configs/demo.yaml').read_text()); raw['output']['root']=str(tmp_path/'out'); raw['experiment']['samples_per_domain']=320; raw['experiment']['max_recourse_instances_per_split']=10; raw['experiment']['oracle_samples']=20; raw['experiment']['robustness_samples']=8; raw['experiment']['generator_settings']['random_candidates']=10; p=tmp_path/'c.yaml'; p.write_text(yaml.safe_dump(raw)); cfg=load_config(p)
    run_experiment(cfg); before=pd.read_csv(tmp_path/'out/csv/baseline_results.csv'); run_experiment(cfg,resume=True); after=pd.read_csv(tmp_path/'out/csv/baseline_results.csv'); assert len(after)==len(before) and set(after['method'])==set(before['method'])

def test_resume_repairs_missing_checkpointed_alpha_artifact(tmp_path):
    root=Path(__file__).resolve().parents[1]
    raw=yaml.safe_load((root/'configs/demo.yaml').read_text()); raw['output']['root']=str(tmp_path/'out')
    raw['experiment']['samples_per_domain']=320; raw['experiment']['max_recourse_instances_per_split']=8
    raw['experiment']['oracle_samples']=20; raw['experiment']['robustness_samples']=8
    raw['experiment']['generators']=['coordinate']; raw['experiment']['baseline_methods']=['cost']
    p=tmp_path/'c2.yaml'; p.write_text(yaml.safe_dump(raw)); cfg=load_config(p)
    run_experiment(cfg)
    path=tmp_path/'out/csv/baseline_results.csv'; frame=pd.read_csv(path)
    frame=frame[~((frame.method=='SAA')&(frame.generator=='coordinate'))]
    frame.to_csv(path,index=False)
    run_experiment(cfg,resume=True)
    repaired=pd.read_csv(path)
    assert ((repaired.method=='SAA')&(repaired.generator=='coordinate')).any()
