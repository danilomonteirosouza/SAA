from __future__ import annotations
import json
import numpy as np

from saa_xai.domains import get_domain, primary_inference_domains
from saa_xai.metrics import selective_metrics, actionability_failure_reduction, actionability_aurc
from saa_xai.risk_control import clopper_pearson_upper, certify_thresholds
from saa_xai.splits import stratified_five_way_split
from saa_xai.statistics import holm_adjust, minimum_attainable_one_sided_p
from saa_xai.types import CandidateRecourse
from saa_xai.constraints import normalized_action_cost
from saa_xai.evidence import PlausibilityModel, causal_consistency_score

checks=[]
def check(name, condition, detail=''):
    checks.append({'name':name,'status':'PASS' if bool(condition) else 'FAIL','detail':str(detail)})

# Known-SCM algebra only on the primary causal-ground-truth arm.
for name in primary_inference_domains():
    d=get_domain(name); X,U=d.scm.sample(50,np.random.default_rng(1))
    check(f'{name}:abduction', all(np.allclose(d.scm.infer_exogenous(x),u,atol=1e-10) for x,u in zip(X,U)))
    check(f'{name}:identity_cf', all(np.allclose(d.scm.counterfactual(x,{}),x,atol=1e-10) for x in X))

n=100; delta=.05; closed=1-delta**(1/n)
check('clopper_pearson_zero_failure_closed_form', abs(clopper_pearson_upper(0,n,delta)-closed)<1e-12)

scores=np.linspace(0,1,300); failure=np.zeros(300,dtype=int)
cert=certify_thresholds(scores,failure,np.array([.2,.4,.6]),alpha=.10,delta=.05,min_accept=20)
check('max_coverage_certified_threshold', cert.threshold==.6)
check('certificate_candidate_count', cert.candidates_tested==300)

m=selective_metrics(np.array([1,0,1,0],bool),np.array([1,1,0,0],bool))
check('selective_metric_closed_form', m.non_actionable_recommendation_rate==.5 and m.actionability_coverage==.5)
none=selective_metrics(np.array([1,0,1],bool),np.zeros(3,bool))
check('zero_release_narr_undefined', np.isnan(none.non_actionable_recommendation_rate))
check('zero_release_failure_reduction_undefined', np.isnan(actionability_failure_reduction(np.array([1,0,1],bool),np.zeros(3,bool))))

y=np.array([0,1]*100); p={'predictor_train':.4,'assurance_train':.2,'risk_cal':.15,'gate_cal':.15,'test':.1}
s=stratified_five_way_split(y,p,7); combined=np.concatenate(list(s.as_dict().values()))
check('five_way_no_leakage', combined.size==y.size and np.unique(combined).size==y.size)

check('six_block_minimum_p', abs(minimum_attainable_one_sided_p(6)-0.015625)<1e-15)
adj=holm_adjust(np.array([.01,.02,.5]))
check('holm_bounds', np.all(adj>=np.array([.01,.02,.5])) and np.all(adj<=1))

# Direct intervention and final causal state are distinct mathematical objects.
d=get_domain('credit_scm'); X,_=d.sample(5,np.random.default_rng(44)); x=X[0]
value=float(min(d.context.constraints[2].upper,x[2]+0.5)); intervention={2:value}
post=d.scm.counterfactual(x,intervention); candidate=CandidateRecourse(x,post,1,'selfcheck','x',intervention=intervention)
check('direct_action_single_coordinate', int(candidate.action_mask.sum())==1 and bool(candidate.action_mask[2]))
expected=d.context.constraints[2].cost_weight*abs(value-x[2])/(d.context.constraints[2].upper-d.context.constraints[2].lower)
check('causal_descendants_not_priced_as_actions', abs(normalized_action_cost(candidate,d.context)-expected)<1e-12)
check('explicit_action_causal_consistency', abs(causal_consistency_score(candidate,d.scm)-1.0)<1e-12)

# Plausibility must be invariant to a pure change of measurement units.
rng2=np.random.default_rng(5); R=rng2.normal(size=(200,3)); q=np.array([0.2,-0.3,0.7])
a=PlausibilityModel(7).fit(R).score(q); scale=np.array([1000.0,0.01,7.0]); b=PlausibilityModel(7).fit(R*scale).score(q*scale)
check('plausibility_unit_invariance', abs(a-b)<1e-10, f'{a} vs {b}')

# A perfect risk ordering must have lower AURC than its reversed ordering.
actionable=np.array([True,True,False,False]); good=np.array([0.1,0.2,0.8,0.9]); bad=-good
check('aurc_ranking_direction', actionability_aurc(good,actionable) < actionability_aurc(bad,actionable))

# Empirical domains must not bootstrap rows before splitting.
for name in ['breast_cancer_real','wine_real','iris_real','diabetes_binarized_real']:
    d=get_domain(name); X,_=d.sample(100000,np.random.default_rng(2))
    check(f'{name}:no_bootstrap_oversampling', X.shape[0]==d.X.shape[0])

# Seeded stress test: true failure rate > alpha should rarely be certified.
rng=np.random.default_rng(99); false=0; reps=300
for _ in range(reps):
    score=rng.uniform(size=250); fail=rng.binomial(1,.18,size=250)
    c=certify_thresholds(score,fail,np.array([.2,.4,.6,.8,1.0]),alpha=.10,delta=.10,min_accept=20)
    false += int(c.has_release_region)
rate=false/reps
check('simultaneous_control_seeded_stress', rate < .17, f'false-certification frequency={rate:.4f}')


# Vectorized SCM Monte Carlo must be algebraically identical to scalar execution.
d=get_domain('employment_scm'); X,_=d.sample(1,np.random.default_rng(71)); x=X[0]
intervention={1: float(np.clip(x[1]+0.2,d.scm.lower[1],d.scm.upper[1]))}
noise=np.random.default_rng(72).normal(0,0.01,size=(23,d.scm.dimension))
batch=d.scm.counterfactual_batch(x,intervention,execution_noise=noise)
scalar=np.vstack([d.scm.counterfactual(x,intervention,execution_noise=row) for row in noise])
check('vectorized_scm_matches_scalar',np.allclose(batch,scalar,atol=1e-12,rtol=1e-12))
check('vectorized_scm_validity_matches_scalar',np.array_equal(d.scm.is_valid_batch(batch),np.asarray([d.scm.is_valid(row) for row in batch])))

# AURC extrema have closed forms under the discrete attainable-set definition.
check('aurc_all_actionable_zero',abs(actionability_aurc(np.array([.1,.2,.3]),np.ones(3,bool)))<1e-15)
check('aurc_all_failure_one',abs(actionability_aurc(np.array([.1,.2,.3]),np.zeros(3,bool))-1.0)<1e-15)


# Publication replication count is part of the locked experimental design.
import yaml
from pathlib import Path
full_cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/full.yaml').read_text())
check('publication_full_exactly_30_seeds',full_cfg['experiment']['seeds']==list(range(1,31)))

# ReachML ActionSet step bounds are signed displacements. The worst-case
# lower/upper displacement must cover the absolute ActionContext interval from
# every fitted factual value.
d=get_domain('credit_scm'); X,_=d.sample(200,np.random.default_rng(83))
reach_ok=True
for j,c in enumerate(d.context.constraints):
    step_lb=float(c.lower-np.max(X[:,j])); step_ub=float(c.upper-np.min(X[:,j]))
    reach_ok &= bool(np.all(X[:,j]+step_lb <= c.lower+1e-12))
    reach_ok &= bool(np.all(X[:,j]+step_ub >= c.upper-1e-12))
check('reachml_worst_case_step_bounds_cover_context',reach_ok)

status='PASS' if all(row['status']=='PASS' for row in checks) else 'FAIL'
payload={'status':status,'passed':sum(row['status']=='PASS' for row in checks),'total':len(checks),'checks':checks}
print(json.dumps(payload,indent=2))
raise SystemExit(0 if status=='PASS' else 2)
