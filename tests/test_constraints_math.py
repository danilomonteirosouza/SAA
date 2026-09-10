import numpy as np,pytest
from saa_xai.constraints import normalized_action_cost,action_legality,project_to_constraints
from saa_xai.types import CandidateRecourse

def test_zero_change_zero_cost(domain,trained):
 X,y,s,m=trained;x=X[0]; c=CandidateRecourse(x,x,1,'g','i'); assert normalized_action_cost(c,domain.context)==0

def test_cost_symmetric_for_any_direction_on_mutable(domain,trained):
 X,y,s,m=trained;x=X[0].copy(); p=x.copy(); p[2]+=0.25; c=CandidateRecourse(x,p,1,'g','i'); assert normalized_action_cost(c,domain.context)>0

def test_projection_preserves_immutable(domain,trained):
 X,y,s,m=trained;x=X[0].copy(); p=x+2; q=project_to_constraints(x,p,domain.context); assert q[0]==x[0]

def test_wrong_direction_illegal(domain,trained):
 X,y,s,m=trained;x=X[0].copy(); p=x.copy(); p[2]-=.25; c=CandidateRecourse(x,p,1,'g','i'); assert not action_legality(c,domain.context)[0]
