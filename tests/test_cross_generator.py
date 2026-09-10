import numpy as np
from saa_xai.cross_generator import leave_one_generator_out

def test_leave_one_out_runs():
    rng=np.random.default_rng(1); splits=['assurance_train','risk_cal','gate_cal','test']; gens=['a','b','c']; e={s:{g:rng.normal(size=(80,6)) for g in gens} for s in splits}; y={s:{g:(e[s][g][:,0]>0) for g in gens} for s in splits}; r=leave_one_generator_out(evidence=e,actionable=y,alpha=.3,delta=.1,seed=1,min_accept=2); assert len(r)==3
