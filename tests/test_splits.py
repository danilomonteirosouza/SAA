import numpy as np
from saa_xai.splits import stratified_five_way_split

def test_split_disjoint_complete():
    y=np.array([0,1]*100); p={'predictor_train':.4,'assurance_train':.2,'risk_cal':.15,'gate_cal':.15,'test':.1}; s=stratified_five_way_split(y,p,1); a=np.concatenate(list(s.as_dict().values())); assert len(a)==len(y) and len(np.unique(a))==len(y)
def test_split_reproducible():
    y=np.array([0,1]*50); p={'predictor_train':.4,'assurance_train':.2,'risk_cal':.15,'gate_cal':.15,'test':.1}; a=stratified_five_way_split(y,p,1); b=stratified_five_way_split(y,p,1); assert np.array_equal(a.test,b.test)
