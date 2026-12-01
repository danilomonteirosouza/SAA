from pathlib import Path
import copy
import sys
import types
import numpy as np
import pytest
import yaml

from saa_xai.config import load_config, Config
from saa_xai.publication import source_publication_preflight, assert_publication_runtime_ready
from saa_xai.protocol import validate_protocol_budget
from saa_xai.domains import primary_domain_protocol, get_domain
from saa_xai.baselines import ReachMLOfficialResponsivenessScorer
from saa_xai.models import make_model
from saa_xai.types import CandidateRecourse

ROOT=Path(__file__).resolve().parents[1]


def test_full_source_publication_preflight_passes():
    payload=source_publication_preflight(load_config(ROOT/'configs/full.yaml'))
    assert payload['status']=='SOURCE_PUBLICATION_READY'
    assert payload['reachml']['version']=='0.2.0a1'
    assert len(payload['primary_target_kinds'])>=5



def test_publication_preflight_allows_operational_cuda_override():
    base=load_config(ROOT/'configs/full.yaml')
    raw=copy.deepcopy(base.raw)
    raw['compute']['backend']='cuda'
    raw['compute']['allow_cpu_fallback']=False
    cfg=Config(raw=raw,path=base.path)
    payload=source_publication_preflight(cfg)
    assert payload['status']=='SOURCE_PUBLICATION_READY'


def test_publication_preflight_still_rejects_locked_compute_changes():
    base=load_config(ROOT/'configs/full.yaml')
    raw=copy.deepcopy(base.raw)
    raw['compute']['dtype']='float32'
    cfg=Config(raw=raw,path=base.path)
    with pytest.raises(RuntimeError,match='differs scientifically'):
        source_publication_preflight(cfg)


def test_publication_preflight_still_rejects_scientific_experiment_changes():
    base=load_config(ROOT/'configs/full.yaml')
    raw=copy.deepcopy(base.raw)
    raw['experiment']['oracle_samples']=int(raw['experiment']['oracle_samples'])+1
    cfg=Config(raw=raw,path=base.path)
    with pytest.raises(RuntimeError,match='differs scientifically'):
        source_publication_preflight(cfg)

def test_protocol_budget_fails_closed_when_too_small():
    raw=yaml.safe_load((ROOT/'configs/full.yaml').read_text())
    exp=copy.deepcopy(raw['experiment']); exp['compute_budget']['max_candidate_recourses']=1
    with pytest.raises(ValueError,match='compute budget exceeded'):
        validate_protocol_budget(exp)


def test_primary_domain_protocol_has_locked_nonlinear_diversity():
    protocol=primary_domain_protocol()
    assert len(protocol)==6
    assert len({v['target_kind'] for v in protocol.values()})>=5
    assert sum(v['target_kind']!='linear' for v in protocol.values())>=5


def test_publication_runtime_preflight_fails_before_run_when_reachml_missing_or_wrong(monkeypatch):
    cfg=load_config(ROOT/'configs/full.yaml')
    import saa_xai.publication as publication
    monkeypatch.setattr(publication.sys,'version_info',(3,12,0))
    monkeypatch.setattr(publication.importlib.metadata,'version',lambda name:'9.9.9')
    with pytest.raises(RuntimeError,match='FULL requires reachml==0.2.0a1'):
        assert_publication_runtime_ready(cfg)


def test_reachml_official_scorer_contract_with_fake_authors_package(monkeypatch):
    class Element:
        actionable=True; lb=-1.; ub=1.; step_direction=0; step_lb=-1.; step_ub=1.
    class ActionSet:
        def __init__(self,frame): self.items={str(c):Element() for c in frame.columns}
        def __getitem__(self,key): return self.items[key]
    class ResponsivenessScorer:
        def __init__(self,action_set,method='sample'): assert method=='sample'
        def __call__(self,frame,model,n=100):
            # Feature 0 has .2 responsiveness, feature 1 has .8, all others .4.
            out=np.full(frame.shape,0.4,float)
            if out.shape[1]>0: out[:,0]=0.2
            if out.shape[1]>1: out[:,1]=0.8
            return out
    fake=types.SimpleNamespace(ActionSet=ActionSet,ResponsivenessScorer=ResponsivenessScorer,__version__='0.2.0a1')
    monkeypatch.setitem(sys.modules,'reachml',fake)
    import importlib.metadata
    original=importlib.metadata.version
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'0.2.0a1' if name=='reachml' else original(name))
    domain=get_domain('credit_scm'); X,y=domain.sample(120,np.random.default_rng(10))
    model=make_model('logistic',2).fit(X,y)
    scorer=ReachMLOfficialResponsivenessScorer(n_samples=7).fit(X,y,model,domain.context)
    c0=CandidateRecourse(X[0],X[0].copy(),1,'g','0',intervention={0:float(X[0,0]+0.1)})
    c1=CandidateRecourse(X[1],X[1].copy(),1,'g','1',intervention={1:float(X[1,1]+0.1)})
    scores=scorer.score([c0,c1],model=model,context=domain.context,rng=np.random.default_rng(5))
    assert np.allclose(scores,[0.8,0.2])
    assert scorer.provenance['revision']=='d8cf19f9ce098446acda27b5f10b3faaeb25c5b9'


def test_icarma_reproduction_is_never_labeled_official():
    text=(ROOT/'src/saa_xai/recourse/published_reference.py').read_text()
    assert 'paper_objective_reproduction_not_official_code' in text
    exp=load_config(ROOT/'configs/full.yaml').experiment
    assert 'icarma_objective_reproduction_2026' in exp['generators']
    assert all(str(x.get('name','')).lower() not in {'icarma','icarma_official'} for x in exp.get('official_generator_plugins',[]))


def test_risk_control_resolution_blocks_structurally_impossible_alpha():
    raw=yaml.safe_load((ROOT/'configs/full.yaml').read_text())
    exp=copy.deepcopy(raw['experiment']); exp['risk_budgets']=[0.01,0.05]
    with pytest.raises(ValueError,match='Risk-control resolution is insufficient'):
        validate_protocol_budget(exp)


def test_publication_runtime_preflight_fails_before_owned_output_is_touched(tmp_path, monkeypatch):
    from saa_xai.pipeline import run_experiment
    from saa_xai.safety import OUTPUT_SENTINEL
    import json
    import saa_xai.publication as publication
    # Environment-independent: simulate the runtime preflight failure (e.g. an
    # unsupported Python for the pinned ReachML).  Without this, a machine that
    # satisfies the preflight would execute the complete 900-block FULL here.
    def _fail(config):
        raise RuntimeError("Publication FULL requires Python >=3.10,<3.13 for reachml==0.2.0a1")
    monkeypatch.setattr(publication, "assert_publication_runtime_ready", _fail)
    base=load_config(ROOT/'configs/full.yaml')
    raw=copy.deepcopy(base.raw); out=tmp_path/'owned'/'full'; out.mkdir(parents=True)
    (out/OUTPUT_SENTINEL).write_text(json.dumps({'owner':'selective-actionability-assurance','scientific_fingerprint':'old'}))
    keep=out/'must_survive.txt'; keep.write_text('sentinel')
    raw['output']['root']=str(out)
    cfg=Config(raw=raw,path=base.path)
    # This validation environment is Python 3.13, while the locked ReachML
    # publication dependency requires 3.10-3.12.  The failure must happen before
    # fresh-output preparation can delete an owned directory.
    with pytest.raises(RuntimeError,match='Python >=3.10,<3.13'):
        run_experiment(cfg)
    assert keep.read_text()=='sentinel'


def test_publication_full_requires_exactly_30_seeds(tmp_path):
    raw=yaml.safe_load((ROOT/'configs/full.yaml').read_text())
    assert raw['experiment']['seeds'] == list(range(1,31))
    raw['experiment']['seeds']=list(range(1,11))
    p=tmp_path/'full_bad_seeds.yaml'; p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match='exactly 30 unique seeds'):
        load_config(p)


def test_code_ocean_config_is_scientifically_identical_to_full_except_output():
    full=load_config(ROOT/'configs/full.yaml')
    co=load_config(ROOT/'configs/code_ocean.yaml')
    assert co.output_root == Path('/results/saa_full')
    assert co.scientific_fingerprint == full.scientific_fingerprint
    payload=source_publication_preflight(co)
    assert payload['status']=='SOURCE_PUBLICATION_READY'


def test_reachml_step_bounds_cover_global_action_context(monkeypatch):
    captured={}
    class Element:
        actionable=True; lb=-1.; ub=1.; step_direction=0; step_lb=-1.; step_ub=1.
    class ActionSet:
        def __init__(self,frame):
            self.items={str(c):Element() for c in frame.columns}; captured['set']=self
        def __getitem__(self,key): return self.items[key]
    class ResponsivenessScorer:
        def __init__(self,action_set,method='sample'): pass
        def __call__(self,frame,model,n=100): return np.zeros(frame.shape,float)
    fake=types.SimpleNamespace(ActionSet=ActionSet,ResponsivenessScorer=ResponsivenessScorer,__version__='0.2.0a1')
    monkeypatch.setitem(sys.modules,'reachml',fake)
    import importlib.metadata
    original=importlib.metadata.version
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'0.2.0a1' if name=='reachml' else original(name))
    domain=get_domain('credit_scm'); X,y=domain.sample(160,np.random.default_rng(42))
    model=make_model('logistic',3).fit(X,y)
    ReachMLOfficialResponsivenessScorer(n_samples=4).fit(X,y,model,domain.context)
    aset=captured['set']
    for j,c in enumerate(domain.context.constraints):
        el=aset[c.name]
        assert np.isclose(el.step_lb, c.lower - np.max(X[:,j]))
        assert np.isclose(el.step_ub, c.upper - np.min(X[:,j]))
        # Every observed factual value can reach both absolute context bounds.
        assert np.all(X[:,j] + el.step_lb <= c.lower + 1e-12)
        assert np.all(X[:,j] + el.step_ub >= c.upper - 1e-12)


def test_single_requirements_file_is_complete_and_legacy_file_is_absent():
    requirement_files=sorted(p.name for p in ROOT.glob('requirements*.txt'))
    assert requirement_files == ['requirements.txt']
    text=(ROOT/'requirements.txt').read_text(encoding='utf-8')
    required=[
        'numpy>=1.26','pandas>=2.0','scikit-learn>=1.4','scipy>=1.11',
        'matplotlib>=3.8','PyYAML>=6.0','joblib>=1.3','pytest>=8.0',
        'pytest-cov>=5.0','torch>=2.2','reachml==0.2.0a1',
        'setuptools>=68.0','wheel>=0.43','build>=1.2',
    ]
    assert all(token in text for token in required)
    assert 'requirements-publication.txt' not in (ROOT/'README.md').read_text(encoding='utf-8')
