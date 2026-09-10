import sys
from pathlib import Path
import numpy as np
import pytest

from saa_xai.baselines import OfficialPaperGateScorerAdapter, load_official_gate_scorer
from saa_xai.types import CandidateRecourse, ActionContext, FeatureConstraint


def _ctx():
    return ActionContext((FeatureConstraint('x',0.0,2.0,True),),budget=2.0)


def test_official_gate_requires_immutable_provenance():
    with pytest.raises(ValueError):
        OfficialPaperGateScorerAdapter('paper',lambda **k:[0.0],{'paper':'p','repository':'r','revision':'main'})


def test_official_gate_validates_score_contract():
    c=CandidateRecourse(np.array([0.]),np.array([1.]),1,'g',0,intervention={0:1.})
    scorer=OfficialPaperGateScorerAdapter('paper',lambda **k:[0.25],{'paper':'p','repository':'r','revision':'abc123'})
    out=scorer.score([c],model=object(),context=_ctx(),rng=np.random.default_rng(0))
    assert np.allclose(out,[0.25])
    bad=OfficialPaperGateScorerAdapter('paper',lambda **k:[np.nan],{'paper':'p','repository':'r','revision':'abc123'})
    with pytest.raises(ValueError): bad.score([c],model=object(),context=_ctx(),rng=np.random.default_rng(0))


def test_official_gate_loader(tmp_path,monkeypatch):
    module=tmp_path/'gateplug.py'
    module.write_text('def score(**kwargs):\n    return [0.1]*len(kwargs["candidates"])\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    scorer=load_official_gate_scorer({'name':'official','score':'gateplug:score','provenance':{'paper':'P','repository':'R','revision':'deadbeef'}})
    assert scorer.name=='official'
