import numpy as np

from saa_xai.constraints import action_legality, normalized_action_cost
from saa_xai.evidence import causal_consistency_score
from saa_xai.oracle import SCMActionabilityOracle
from saa_xai.types import CandidateRecourse


def test_direct_action_is_distinct_from_causal_descendant_changes(domain, trained):
    X, y, split, model = trained
    x = X[split.test[0]].copy()
    # In credit_scm, income (2) causally changes savings/debt; act only on income.
    intervention = {2: float(min(domain.context.constraints[2].upper, x[2] + 0.5))}
    post = domain.scm.counterfactual(x, intervention)
    candidate = CandidateRecourse(x, post, 1, 'causal_test', 'i', intervention=intervention)
    assert candidate.action_mask.sum() == 1
    assert candidate.action_mask[2]
    assert candidate.changed_mask.sum() >= candidate.action_mask.sum()
    # Cost and legality concern the action, not downstream changes.
    expected = domain.context.constraints[2].cost_weight * abs(intervention[2]-x[2]) / (
        domain.context.constraints[2].upper-domain.context.constraints[2].lower
    )
    assert np.isclose(normalized_action_cost(candidate, domain.context), expected)
    assert action_legality(candidate, domain.context)[0]
    assert np.isclose(causal_consistency_score(candidate, domain.scm), 1.0)


def test_oracle_uses_explicit_intervention_not_full_state_delta(domain, trained):
    X, y, split, model = trained
    x = X[split.test[0]].copy()
    intervention = {2: float(min(domain.context.constraints[2].upper, x[2] + 0.5))}
    post = domain.scm.counterfactual(x, intervention)
    causal = CandidateRecourse(x, post, 1, 'causal_test', 'i', intervention=intervention)
    # If downstream changes were reinterpreted as direct actions the counterfactual
    # semantics and action cost would differ. The oracle must retain the one-action plan.
    oracle = SCMActionabilityOracle(domain.scm, model, domain.context, n_samples=20, success_threshold=0.1)
    outcome = oracle.evaluate(causal, np.random.default_rng(9))
    assert outcome.legal
    assert np.isclose(outcome.mean_cost, normalized_action_cost(causal, domain.context))


def test_noncausal_candidate_infers_intervention_from_changed_state():
    x=np.array([0.0, 1.0, 2.0])
    p=np.array([0.0, 1.5, 2.0])
    c=CandidateRecourse(x,p,1,'plain','i')
    assert c.intervention_dict()=={1:1.5}
    assert np.array_equal(c.action_mask, np.array([False,True,False]))
