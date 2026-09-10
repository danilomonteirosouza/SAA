import numpy as np
from saa_xai.models import make_model
from saa_xai.runtime import resolve_compute_runtime

def test_cpu_provider_manifest():
 X=np.array([[0.],[1.],[2.],[3.]]); y=np.array([0,0,1,1]); m=make_model('logistic',1).fit(X,y).attach_runtime(resolve_compute_runtime({'backend':'cpu'})); assert m.provider_manifest()['active_provider']=='cpu_sklearn' and m.predict_proba(X).shape==(4,2)

def test_provider_manifest_reports_cpu_after_cuda_prediction_fallback(monkeypatch):
    from types import SimpleNamespace
    X=np.array([[0.],[1.],[2.],[3.]]); y=np.array([0,0,1,1])
    runtime=SimpleNamespace(use_cuda=True,allow_cpu_fallback=True,dtype='float64',device='cuda:0',max_batch_size=4,min_batch_size=1)
    m=make_model('logistic',1).fit(X,y).attach_runtime(runtime)
    monkeypatch.setattr(m,'_cuda_logistic_proba',lambda X: (_ for _ in ()).throw(RuntimeError('synthetic cuda failure')))
    p=m.predict_proba(X)
    assert p.shape==(4,2)
    assert m.provider_manifest()['active_provider']=='cpu_sklearn_fallback'
    assert m.provider_manifest()['last_fallback_reason'].startswith('cuda_prediction_fallback:')
