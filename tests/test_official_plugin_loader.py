import sys, types
import numpy as np
from saa_xai.recourse.official_adapters import load_official_paper_adapter


def test_yaml_safe_official_plugin_loader_executes_pinned_wrapper(domain, trained):
    X,y,split,model=trained
    module=types.ModuleType('dummy_paper_wrapper')
    module.generate=lambda **kw: {'proposed': kw['x'].copy(), 'intervention': {}}
    sys.modules[module.__name__]=module
    try:
        adapter=load_official_paper_adapter({
            'name':'paper_method', 'generate':'dummy_paper_wrapper:generate',
            'provenance':{'paper':'peer-reviewed paper','repository':'https://example.invalid/repo','revision':'abc123'}
        })
        c=adapter.generate(X[split.test[0]],model=model,context=domain.context,target_class=1,rng=np.random.default_rng(1),instance_id='x')
        assert c.generator=='paper_method'
        assert c.metadata['official_provenance']['revision']=='abc123'
    finally:
        sys.modules.pop(module.__name__,None)

def test_official_plugin_rejects_mutable_branch_alias():
    import pytest
    from saa_xai.recourse.official_adapters import OfficialPaperRecourseAdapter
    with pytest.raises(ValueError,match='immutable'):
        OfficialPaperRecourseAdapter('x',lambda **k:k['x'],{'paper':'p','repository':'r','revision':'main'})
