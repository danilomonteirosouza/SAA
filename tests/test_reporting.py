from pathlib import Path
import pandas as pd
from saa_xai.reporting import generate_reports

def test_reporting_from_csv(tmp_path):
    csv=tmp_path/'csv'; csv.mkdir()
    pd.DataFrame({'method':['SAA','SAA'],'alpha':[.1,.1],'narr':[.1,.2],'coverage':[.5,.6],'useful_coverage':[.4,.5],'aurc':[.2,.3]}).to_csv(csv/'baseline_results.csv',index=False)
    pd.DataFrame({'method':['SAA','SAA'],'coverage':[0,1],'risk':[0,.2]}).to_csv(csv/'risk_coverage.csv',index=False)
    out=generate_reports(tmp_path); assert any(p.suffix=='.pdf' for p in out) and (tmp_path/'tables/method_summary.tex').exists()

import numpy as np
from saa_xai.reporting import _macro_risk_coverage

def test_macro_curve_uses_common_grid_and_equal_unit_weight():
    frame=pd.DataFrame([
        {'analysis_scope':'primary','dataset':'a','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':0.0,'risk':0.0},
        {'analysis_scope':'primary','dataset':'a','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':0.5,'risk':0.2},
        {'analysis_scope':'primary','dataset':'a','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':1.0,'risk':0.4},
        {'analysis_scope':'primary','dataset':'b','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':0.0,'risk':0.0},
        {'analysis_scope':'primary','dataset':'b','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':1.0,'risk':0.8},
    ])
    out=_macro_risk_coverage(frame,grid_points=3)
    assert np.allclose(out.coverage,[0,.5,1])
    assert np.allclose(out.risk,[0,.5,.6])
    assert set(out.n_units)=={2}

def test_macro_curve_deduplicates_alpha_repeats():
    base=pd.DataFrame([
        {'analysis_scope':'primary','dataset':'a','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':0.0,'risk':0.0},
        {'analysis_scope':'primary','dataset':'a','model':'m','seed':1,'generator':'g','method':'SAA','alpha':.05,'coverage':1.0,'risk':0.5},
    ])
    dup=pd.concat([base,base.assign(alpha=.10)],ignore_index=True)
    out=_macro_risk_coverage(dup,grid_points=2)
    assert set(out.n_units)=={1}
    assert np.isclose(out.iloc[-1].risk,.5)
