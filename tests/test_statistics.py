import numpy as np,pandas as pd
from saa_xai.statistics import aggregate_dataset_blocks,paired_dataset_test,bootstrap_mean_ci

def test_dataset_block_not_seed_block():
    f=pd.DataFrame({'dataset':['a','a','b','b']*2,'method':['A']*4+['B']*4,'m':[1,1,2,2,0,0,1,1]}); g=aggregate_dataset_blocks(f,metric='m'); assert len(g)==4
def test_paired_direction():
    f=pd.DataFrame({'dataset':['a','b','c','a','b','c'],'method':['A']*3+['B']*3,'m':[1,2,3,2,3,4]}); r=paired_dataset_test(f,metric='m',method_a='A',method_b='B',higher_is_better=False); assert r.wins==3
def test_bootstrap_ci_order(): assert bootstrap_mean_ci(np.arange(10.),samples=200,seed=1)[0] < bootstrap_mean_ci(np.arange(10.),samples=200,seed=1)[1]
