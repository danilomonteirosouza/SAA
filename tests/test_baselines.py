import numpy as np
from saa_xai.baselines import default_baseline_scorers
from saa_xai.types import CandidateRecourse

def test_all_baseline_scores_finite(domain,trained):
    X,y,s,m=trained; cs=[CandidateRecourse(X[i],X[i].copy(),1,'t',str(i)) for i in s.test[:3]]
    for scorer in default_baseline_scorers():
        q=scorer.score(cs,model=m,context=domain.context,rng=np.random.default_rng(1)); assert q.shape==(3,) and np.all(np.isfinite(q))
