from __future__ import annotations

"""Transparent in-project reference generators inspired by peer-reviewed recourse families.

These are *not* labelled as exact reproductions of third-party implementations.  Exact
paper-code comparisons use :mod:`saa_xai.recourse.official_adapters` and must carry
package/commit provenance.  The reference generators are useful for generator-diversity,
ablation and stress tests without creating false attribution.
"""

from dataclasses import dataclass
import heapq
import itertools
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .base import RecourseGenerator
from ..constraints import normalized_action_cost, project_to_constraints
from ..scm import LinearGaussianSCM
from ..types import ActionContext, CandidateRecourse


def _candidate(x, proposal, target_class, name, instance_id, metadata=None, intervention=None):
    return CandidateRecourse(
        original=np.asarray(x, float), proposed=np.asarray(proposal, float),
        target_class=int(target_class), generator=name, instance_id=instance_id,
        metadata=dict(metadata or {}), intervention=intervention,
    )


@dataclass
class FACEReferenceRecourse(RecourseGenerator):
    """Graph-path feasible recourse reference following the FACE design family."""
    k_neighbors: int = 12
    density_quantile: float = 0.90
    name: str = "face_reference"
    _X: np.ndarray | None = None
    _y: np.ndarray | None = None
    _graph: list[list[tuple[int, float]]] | None = None
    _scale: np.ndarray | None = None

    def __post_init__(self):
        if self.k_neighbors < 1:
            raise ValueError("k_neighbors must be positive")
        if not 0.0 <= self.density_quantile <= 1.0:
            raise ValueError("density_quantile must lie in [0,1]")

    def fit(self, X, y, model, context):
        X = np.asarray(X, float)
        self._X = X.copy(); self._y = np.asarray(y, int).copy()
        if X.shape[0] < 2:
            self._graph = [[] for _ in range(X.shape[0])]
            return self
        k = min(max(2, self.k_neighbors), X.shape[0])
        scale = np.std(X, axis=0, ddof=1); scale[scale < 1e-9] = 1.0
        self._scale = scale
        Z = X / scale
        nn = NearestNeighbors(n_neighbors=k).fit(Z)
        dist, ind = nn.kneighbors(Z)
        positive = dist[:, 1:][dist[:, 1:] > 0]
        radius = float(np.quantile(positive, self.density_quantile)) if positive.size else np.inf
        graph = [[] for _ in range(X.shape[0])]
        for i in range(X.shape[0]):
            for d, j in zip(dist[i, 1:], ind[i, 1:]):
                if d <= radius:
                    w = float(np.linalg.norm((X[i] - X[j]) / scale))
                    graph[i].append((int(j), w))
        self._graph = graph
        return self

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        if self._X is None or self._graph is None or self._scale is None:
            raise RuntimeError("FACEReferenceRecourse is not fitted")
        x = np.asarray(x, float)
        target_nodes = np.flatnonzero(model.predict(self._X) == target_class)
        if target_nodes.size == 0:
            return _candidate(x, x, target_class, self.name, instance_id, {"status":"no_target_training_node"})
        k = min(max(1, self.k_neighbors), self._X.shape[0])
        nn = NearestNeighbors(n_neighbors=k).fit(self._X / self._scale)
        d0, i0 = nn.kneighbors((x / self._scale).reshape(1,-1))
        dist = {int(j): float(d) for d,j in zip(d0[0], i0[0])}
        prev: dict[int,int] = {}
        queue = [(v,k_) for k_,v in dist.items()]
        heapq.heapify(queue); visited=set(); target_set=set(map(int,target_nodes))
        hit=None
        while queue:
            cost,node=heapq.heappop(queue)
            if node in visited: continue
            visited.add(node)
            if node in target_set:
                hit=node; break
            for nxt,w in self._graph[node]:
                new=cost+w
                if new < dist.get(nxt, np.inf):
                    dist[nxt]=new; prev[nxt]=node; heapq.heappush(queue,(new,nxt))
        if hit is None:
            # deterministic fallback: nearest target point in graph support
            hit=int(target_nodes[np.argmin(np.linalg.norm((self._X[target_nodes]-x)/self._scale,axis=1))])
        proposal = project_to_constraints(x, self._X[hit], context)
        return _candidate(x, proposal, target_class, self.name, instance_id, {"graph_target_index":hit})


@dataclass
class CAREReferenceRecourse(RecourseGenerator):
    """Multi-objective actionable-recourse reference following CARE desiderata."""
    n_candidates: int = 256
    rounds: int = 3
    name: str = "care_reference"
    _X: np.ndarray | None = None
    _scale: np.ndarray | None = None

    def __post_init__(self):
        if self.n_candidates < 1 or self.rounds < 1:
            raise ValueError("CARE reference search sizes must be positive")

    def fit(self, X, y, model, context):
        self._X=np.asarray(X,float).copy()
        self._scale=np.std(self._X,axis=0,ddof=1); self._scale[self._scale<1e-9]=1.0
        return self

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        x=np.asarray(x,float)
        proposals=[]
        mutable=np.array([c.mutable for c in context.constraints],bool)
        for _ in range(max(1,self.rounds)):
            for _ in range(max(8,self.n_candidates//max(1,self.rounds))):
                p=x.copy()
                for j,c in enumerate(context.constraints):
                    if not mutable[j] or rng.random()>0.45: continue
                    lo=max(c.lower,x[j]) if c.direction=="increase" else c.lower
                    hi=min(c.upper,x[j]) if c.direction=="decrease" else c.upper
                    if hi < lo:
                        continue
                    p[j]=rng.uniform(lo,hi)
                p=project_to_constraints(x,p,context)
                proposals.append(p)
        P=np.asarray(proposals,float)
        prob=model.predict_proba(P)[:,target_class]
        validity=1.0-prob
        cand=[_candidate(x,p,target_class,self.name,instance_id) for p in P]
        cost=np.array([normalized_action_cost(c,context) for c in cand])
        sparsity=np.mean(~np.isclose(P,x[None,:]),axis=1)
        if self._X is not None:
            # Soundness/plausibility proxy: nearest observed standardized distance.
            nn=NearestNeighbors(n_neighbors=1).fit(self._X/self._scale)
            plaus=nn.kneighbors(P/self._scale,return_distance=True)[0][:,0]
        else: plaus=np.zeros(P.shape[0])
        feasible=(prob>=0.5)&(cost<=context.budget+1e-12)
        objective=3.0*validity + cost + 0.35*sparsity + 0.25*plaus
        if np.any(feasible):
            idx=np.flatnonzero(feasible)[np.argmin(objective[feasible])]
        else:
            idx=int(np.argmin(objective))
        return _candidate(x,P[idx],target_class,self.name,instance_id,{"population":len(P)})


@dataclass
class IndividualizedCausalOracleRecourse(RecourseGenerator):
    """Non-amortized individualized causal oracle used as a transparent comparator.

    It solves the causal intervention objective with hard feature constraints and
    individualized cost weights.  It is *not* called iCARMA because iCARMA is an
    amortized neural solver; the official iCARMA adapter is separate.
    """
    scm: LinearGaussianSCM
    n_candidates: int = 512
    name: str = "individualized_causal_oracle"

    def __post_init__(self):
        if self.n_candidates < 1:
            raise ValueError("n_candidates must be positive")

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        x=np.asarray(x,float)
        best=x.copy(); best_obj=np.inf; found=False; best_intervention={}
        mutable=[j for j,c in enumerate(context.constraints) if c.mutable]
        for _ in range(self.n_candidates):
            intervention={}
            for j in mutable:
                if rng.random()>0.40: continue
                c=context.constraints[j]
                lo=max(c.lower,x[j]) if c.direction=="increase" else c.lower
                hi=min(c.upper,x[j]) if c.direction=="decrease" else c.upper
                if hi < lo:
                    continue
                val=rng.uniform(lo,hi)
                if c.step is not None:
                    val=x[j]+round((val-x[j])/c.step)*c.step
                intervention[j]=float(np.clip(val,c.lower,c.upper))
            post=self.scm.counterfactual(x,intervention)
            cnd=_candidate(x,post,target_class,self.name,instance_id, intervention=intervention)
            prob=float(model.predict_proba(post.reshape(1,-1))[0,target_class])
            cost=normalized_action_cost(cnd,context)
            valid=(prob>=0.5 and cost<=context.budget+1e-12 and self.scm.is_valid(post))
            obj=cost + 4.0*(1.0-prob)
            if (valid and not found) or (valid==found and obj<best_obj):
                best=post; best_obj=obj; found=valid; best_intervention=dict(intervention)
        return _candidate(x,best,target_class,self.name,instance_id,{"valid_found":found}, intervention=best_intervention)


@dataclass
class CausalMOEAReferenceRecourse(RecourseGenerator):
    """Causal multi-objective evolutionary-search reference for 2026-style MOEA CEs."""
    scm: LinearGaussianSCM
    population: int = 96
    generations: int = 5
    name: str = "causal_moea_reference"

    def __post_init__(self):
        if self.population < 1 or self.generations < 1:
            raise ValueError("MOEA reference search sizes must be positive")

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        x=np.asarray(x,float); mutable=[j for j,c in enumerate(context.constraints) if c.mutable]
        pop=[{} for _ in range(self.population)]
        def mutate(base):
            a=dict(base)
            if not mutable: return a
            j=int(rng.choice(mutable)); c=context.constraints[j]
            lo=max(c.lower,x[j]) if c.direction=="increase" else c.lower
            hi=min(c.upper,x[j]) if c.direction=="decrease" else c.upper
            if hi < lo:
                return a
            val=rng.uniform(lo,hi)
            if c.step is not None: val=x[j]+round((val-x[j])/c.step)*c.step
            a[j]=float(np.clip(val,c.lower,c.upper)); return a
        pop=[mutate({}) for _ in range(self.population)]
        best=x.copy(); best_tuple=(1,np.inf,np.inf,np.inf); best_action={}
        for _ in range(self.generations):
            scored=[]
            for a in pop:
                post=self.scm.counterfactual(x,a)
                cnd=_candidate(x,post,target_class,self.name,instance_id, intervention=a)
                prob=float(model.predict_proba(post.reshape(1,-1))[0,target_class])
                cost=normalized_action_cost(cnd,context)
                sparsity=len(a)/max(1,len(mutable))
                causal_invalid=0.0 if self.scm.is_valid(post) else 1.0
                obj=(1 if prob<0.5 else 0, cost, sparsity, causal_invalid + (1-prob))
                scored.append((obj,a,post))
                if obj<best_tuple: best_tuple=obj; best=post; best_action=dict(a)
            scored.sort(key=lambda z:z[0])
            elites=[a for _,a,_ in scored[:max(4,self.population//4)]]
            pop=[mutate(elites[i%len(elites)]) for i in range(self.population)]
        return _candidate(x,best,target_class,self.name,instance_id,{"objective":best_tuple}, intervention=best_action)


@dataclass
class ICARMAObjectiveReproduction2026(RecourseGenerator):
    """Transparent paper-objective reproduction for individualized actionability.

    This is not the authors' amortized iCARMA neural implementation. No official
    public code repository was linked from the FAccT 2026 paper at the review
    cutoff. The class reproduces the paper's key *objective semantics*: per-person
    hard actionability masks, per-person soft cost preferences, causal descendants
    generated by the SCM, and cost charged only to direct interventions.
    """
    scm: LinearGaussianSCM
    n_candidates: int = 256
    actionable_fraction: float = 0.75
    preference_sigma: float = 0.35
    name: str = "icarma_objective_reproduction_2026"
    publication: str = "Budde et al., FAccT 2026"
    implementation_kind: str = "paper_objective_reproduction_not_official_code"

    def __post_init__(self):
        if self.n_candidates < 1:
            raise ValueError("n_candidates must be positive")
        if not 0.0 < self.actionable_fraction <= 1.0:
            raise ValueError("actionable_fraction must lie in (0,1]")
        if self.preference_sigma < 0:
            raise ValueError("preference_sigma must be nonnegative")

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        x = np.asarray(x, dtype=float)
        mutable = [j for j, c in enumerate(context.constraints) if c.mutable]
        if not mutable:
            return _candidate(x, x, target_class, self.name, instance_id, {"status": "no_mutable_feature"}, intervention={})
        # Individual hard constraints: a deterministic experiment RNG chooses the
        # subset of globally mutable features available to this individual.
        keep_n = max(1, int(np.ceil(self.actionable_fraction * len(mutable))))
        hard_allowed = sorted(map(int, rng.choice(mutable, size=keep_n, replace=False)))
        # Individual soft preferences: positive feature-specific cost multipliers.
        preference = {j: float(np.exp(rng.normal(0.0, self.preference_sigma))) for j in hard_allowed}
        best_state = x.copy(); best_action: dict[int, float] = {}; best_obj = np.inf; found = False
        for _ in range(self.n_candidates):
            action: dict[int, float] = {}
            for j in hard_allowed:
                if rng.random() > 0.42:
                    continue
                c = context.constraints[j]
                lo = max(c.lower, x[j]) if c.direction == "increase" else c.lower
                hi = min(c.upper, x[j]) if c.direction == "decrease" else c.upper
                if hi < lo:
                    continue
                value = float(rng.uniform(lo, hi))
                if c.step is not None:
                    value = float(x[j] + round((value - x[j]) / c.step) * c.step)
                action[j] = float(np.clip(value, c.lower, c.upper))
            post = self.scm.counterfactual(x, action)
            candidate = _candidate(x, post, target_class, self.name, instance_id, intervention=action)
            prob = float(model.predict_proba(post.reshape(1, -1))[0, target_class])
            individualized_cost = 0.0
            for j, delta in enumerate(candidate.action_delta):
                if abs(delta) <= 1e-12:
                    continue
                c = context.constraints[j]
                individualized_cost += preference.get(j, 1.0) * c.cost_weight * abs(float(delta)) / (c.upper - c.lower)
            valid = self.scm.is_valid(post) and individualized_cost <= context.budget + 1e-12 and prob >= 0.5
            # Paper-inspired hinge term plus individualized action cost. This is a
            # search reproduction of the objective, not the amortized architecture.
            hinge = max(0.0, 0.5 - prob)
            objective = individualized_cost + 4.0 * hinge + 0.02 * len(action)
            if (valid and not found) or (valid == found and objective < best_obj):
                found = bool(valid); best_obj = float(objective); best_state = post; best_action = dict(action)
        return _candidate(
            x, best_state, target_class, self.name, instance_id,
            {
                "valid_found": found,
                "hard_allowed": hard_allowed,
                "soft_preference_weights": preference,
                "implementation_kind": self.implementation_kind,
                "paper": self.publication,
            },
            intervention=best_action,
        )
