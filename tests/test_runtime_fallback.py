import pytest
from saa_xai.runtime import resolve_compute_runtime

def test_requested_cuda_has_explicit_outcome():
 r=resolve_compute_runtime({'backend':'cuda','allow_cpu_fallback':True}); assert (r.backend=='cuda') or (r.backend=='cpu' and r.fallback_reason=='cuda_unavailable')

def test_requested_cuda_without_fallback():
 try: r=resolve_compute_runtime({'backend':'cuda','allow_cpu_fallback':False})
 except RuntimeError: return
 assert r.backend=='cuda'

def test_provider_manifest_preserves_cumulative_fallback_history(monkeypatch):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from saa_xai.models import BinaryModel
    class Runtime:
        use_cuda=True; allow_cpu_fallback=True; dtype='float64'; device='cuda:0'; max_batch_size=8; min_batch_size=1
    est=LogisticRegression().fit(np.array([[0.],[1.],[2.],[3.]]),np.array([0,0,1,1]))
    model=BinaryModel(est,'logistic').attach_runtime(Runtime())
    def boom(X): raise RuntimeError('simulated')
    monkeypatch.setattr(model,'_cuda_logistic_proba',boom)
    model.predict_proba(np.array([[1.5]]))
    model.predict_proba(np.array([[2.5]]))
    manifest=model.provider_manifest()
    assert manifest['fallback_count']==2
    assert 'cuda_prediction_fallback:RuntimeError' in manifest['fallback_reasons']
