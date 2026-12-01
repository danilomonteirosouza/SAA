from __future__ import annotations

from abc import ABC, abstractmethod
import itertools
import math
import numpy as np

from .constraints import action_legality, normalized_action_cost, project_to_constraints
from .evidence import implementation_robustness_score
from .models import BinaryModel
from .types import ActionContext, CandidateRecourse


class GateScorer(ABC):
    name: str
    publication: str | None = None

    def fit(self, X, y, model, context):
        return self

    @abstractmethod
    def score(self, candidates: list[CandidateRecourse], *, model: BinaryModel, context: ActionContext, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


class CostScorer(GateScorer):
    name = "cost"
    def score(self, candidates, *, model, context, rng):
        denom = context.budget if context.budget > 0 else 1.0
        return np.asarray([normalized_action_cost(candidate, context) / denom for candidate in candidates], dtype=float)


class DistanceScorer(GateScorer):
    name = "distance"
    def score(self, candidates, *, model, context, rng):
        values=[]
        for candidate in candidates:
            total=0.0
            for index,constraint in enumerate(context.constraints):
                span=constraint.upper-constraint.lower
                total += abs(candidate.action_delta[index])/span
            values.append(total)
        return np.asarray(values,float)


class PredictiveUncertaintyScorer(GateScorer):
    name = "predictive_uncertainty"
    def score(self,candidates,*,model,context,rng):
        return np.asarray([1.0-float(model.predict_proba(c.proposed.reshape(1,-1))[0,c.target_class]) for c in candidates],float)


class CandidateVerificationScorer(GateScorer):
    """Candidate-specific legality/nominal-validity control; not a paper baseline."""
    name = "candidate_verification_control"
    def score(self,candidates,*,model,context,rng):
        out=[]
        for c in candidates:
            legal,_=action_legality(c,context)
            target=int(model.predict(c.proposed.reshape(1,-1))[0])==c.target_class
            out.append(0.0 if legal and target else 1.0)
        return np.asarray(out,float)


def _allowed_feature_values(x: float, constraint, *, max_points: int = 17) -> np.ndarray:
    if not constraint.mutable:
        return np.asarray([x],float)
    lo,hi=float(constraint.lower),float(constraint.upper)
    if constraint.direction=="increase": lo=max(lo,x)
    if constraint.direction=="decrease": hi=min(hi,x)
    if hi < lo: return np.asarray([x],float)
    if constraint.step is not None:
        start=math.ceil((lo-x)/constraint.step-1e-10)
        stop=math.floor((hi-x)/constraint.step+1e-10)
        vals=x+np.arange(start,stop+1)*constraint.step
        if vals.size>max_points:
            idx=np.unique(np.linspace(0,vals.size-1,max_points).round().astype(int)); vals=vals[idx]
    else:
        vals=np.linspace(lo,hi,max_points)
    vals=np.unique(np.concatenate([vals,[x]]))
    return vals[(vals>=constraint.lower-1e-9)&(vals<=constraint.upper+1e-9)]


class ReachableSetVerificationScorer(GateScorer):
    """Reachable-set recourse verification for this project's independent action sets.

    This implements the ICLR-2024 verification principle on the project's finite
    discretized action set.  A score of 0 means a favorable reachable state was
    verified; 1 means no state was certified within the exact/enumerated set.
    When the full Cartesian set is larger than ``max_states``, the method is
    conservative: it may return 1 (unknown/no certificate) but never fabricates
    a verified positive state.
    """
    name = "reachable_set_verification_adapted_iclr2024"
    publication = "Kothari et al., ICLR 2024"
    adaptation = "candidate-support gate adaptation; not the paper authors' original deployment task"
    def __init__(self,max_states:int=50000,max_points_per_feature:int=13):
        self.max_states=int(max_states); self.max_points_per_feature=int(max_points_per_feature)

    def _verified(self,candidate,model,context):
        x=candidate.original
        changed=set(np.flatnonzero(candidate.action_mask).tolist())
        grids=[_allowed_feature_values(float(x[j]),c,max_points=self.max_points_per_feature) if j in changed else np.asarray([x[j]],float) for j,c in enumerate(context.constraints)]
        sizes=[len(g) for g in grids]
        total=int(np.prod(sizes,dtype=np.int64)) if sizes else 1
        target=candidate.target_class
        # Exact enumeration whenever tractable.
        if total <= self.max_states:
            batch=[]
            for values in itertools.product(*grids):
                p=project_to_constraints(x,np.asarray(values,float),context)
                cnd=CandidateRecourse(x,p,target,"verification",candidate.instance_id)
                if normalized_action_cost(cnd,context) <= context.budget+1e-12:
                    batch.append(p)
                    if len(batch)>=2048:
                        if np.any(model.predict(np.asarray(batch))==target): return True
                        batch=[]
            return bool(batch and np.any(model.predict(np.asarray(batch))==target))
        # Conservative finite search: single-feature and pairwise reachable states.
        states=[x.copy()]
        mutable=[j for j,c in enumerate(context.constraints) if c.mutable]
        for j in mutable:
            for v in grids[j]:
                p=x.copy(); p[j]=v; states.append(project_to_constraints(x,p,context))
        for a,b in itertools.combinations(mutable,2):
            for va in grids[a]:
                for vb in grids[b]:
                    if len(states)>=self.max_states: break
                    p=x.copy(); p[a]=va; p[b]=vb; states.append(project_to_constraints(x,p,context))
                if len(states)>=self.max_states: break
            if len(states)>=self.max_states: break
        valid=[]
        for p in states:
            cnd=CandidateRecourse(x,p,target,"verification",candidate.instance_id)
            if normalized_action_cost(cnd,context)<=context.budget+1e-12: valid.append(p)
        return bool(valid and np.any(model.predict(np.asarray(valid))==target))

    def score(self,candidates,*,model,context,rng):
        return np.asarray([0.0 if self._verified(c,model,context) else 1.0 for c in candidates],float)


class FeatureResponsivenessScorer(GateScorer):
    """Monte-Carlo feature responsiveness baseline following ICLR-2025 semantics.

    For each actionable feature, feasible interventions are sampled while all
    other directly actionable coordinates are held fixed.  The per-instance
    responsiveness is the maximum probability of reaching the target across
    features; the gate risk score is ``1-responsiveness``.
    """
    name = "feature_responsiveness_adapted_iclr2025"
    publication = "Cheon et al., ICLR 2025"
    adaptation = "changed-feature candidate-release adaptation; not the paper authors' original deployment task"
    def __init__(self,n_samples:int=96): self.n_samples=int(n_samples)
    def score(self,candidates,*,model,context,rng):
        values=[]
        for c in candidates:
            x=c.original; best=0.0
            changed=set(np.flatnonzero(c.action_mask).tolist())
            for j,constraint in enumerate(context.constraints):
                if not constraint.mutable or j not in changed: continue
                grid=_allowed_feature_values(float(x[j]),constraint,max_points=max(5,min(self.n_samples,25)))
                if constraint.step is None and grid.size < self.n_samples:
                    lo,hi=grid.min(),grid.max(); draws=rng.uniform(lo,hi,size=self.n_samples)
                else:
                    draws=rng.choice(grid,size=self.n_samples,replace=True)
                P=np.repeat(x.reshape(1,-1),self.n_samples,axis=0); P[:,j]=draws
                for row in range(P.shape[0]): P[row]=project_to_constraints(x,P[row],context)
                # Filter individual-budget violations, as responsiveness is over feasible actions.
                keep=[]
                for row,p in enumerate(P):
                    cnd=CandidateRecourse(x,p,c.target_class,"frs",c.instance_id)
                    if normalized_action_cost(cnd,context)<=context.budget+1e-12: keep.append(row)
                if keep:
                    response=float(np.mean(model.predict(P[keep])==c.target_class)); best=max(best,response)
            values.append(1.0-best)
        return np.asarray(values,float)


class ExecutionResponsivenessControl(GateScorer):
    name="execution_robustness_control"
    def __init__(self,n_samples=64): self.n_samples=int(n_samples)
    def score(self,candidates,*,model,context,rng):
        vals=[]
        for c in candidates:
            local=np.random.default_rng(rng.integers(0,2**32-1))
            vals.append(1.0-implementation_robustness_score(c,model,context,local,n_samples=self.n_samples))
        return np.asarray(vals,float)


class RandomScorer(GateScorer):
    name="random"
    def score(self,candidates,*,model,context,rng): return rng.uniform(0,1,size=len(candidates))



class OfficialPaperGateScorerAdapter(GateScorer):
    """Strict adapter for an exact external published gate/scoring implementation.

    The wrapped callable must return one finite lower-is-safer score per candidate.
    Scientific provenance must identify the paper, repository and immutable revision.
    """
    def __init__(self, name: str, score_fn, provenance: dict):
        self.name=str(name).strip()
        if not self.name:
            raise ValueError("Official gate adapter requires a non-empty name")
        self.score_fn=score_fn
        self.provenance=dict(provenance or {})
        required={"paper","repository","revision"}
        missing=required-set(self.provenance)
        if missing:
            raise ValueError(f"Official gate adapter requires provenance fields: {sorted(missing)}")
        for field in sorted(required):
            if not str(self.provenance[field]).strip():
                raise ValueError(f"Official gate provenance field {field!r} must be non-empty")
        revision=str(self.provenance["revision"]).strip()
        if revision.lower() in {"main","master","head","latest","current"}:
            raise ValueError("revision must be immutable; branch aliases are not accepted")
        self.publication=str(self.provenance["paper"])
        self.adaptation="exact external implementation through a pinned local wrapper"

    def score(self,candidates,*,model,context,rng):
        values=self.score_fn(candidates=candidates,model=model,context=context,rng=rng)
        out=np.asarray(values,dtype=float)
        if out.shape != (len(candidates),):
            raise ValueError("Official gate scorer must return one score per candidate")
        if np.any(~np.isfinite(out)):
            raise ValueError("Official gate scorer returned non-finite scores")
        return out


def _load_gate_callable(path: str):
    import importlib
    if ":" not in str(path):
        raise ValueError("Callable path must use module:attribute syntax")
    module_name, attribute = str(path).split(":",1)
    module=importlib.import_module(module_name)
    value=getattr(module,attribute,None)
    if not callable(value):
        raise TypeError(f"Configured callable is missing or not callable: {path}")
    return value


def load_official_gate_scorer(spec: dict) -> OfficialPaperGateScorerAdapter:
    raw=dict(spec)
    name=str(raw.get("name","")).strip()
    path=str(raw.get("score","")).strip()
    if not name or not path:
        raise ValueError("Official gate plugin requires name and score=module:function")
    return OfficialPaperGateScorerAdapter(name,_load_gate_callable(path),dict(raw.get("provenance",{})))

def default_baseline_scorers(settings: dict | None = None, methods: list[str] | None = None) -> list[GateScorer]:
    settings = dict(settings or {})
    scorers: list[GateScorer] = [
        CostScorer(), DistanceScorer(), PredictiveUncertaintyScorer(),
        CandidateVerificationScorer(),
        ReachableSetVerificationScorer(
            max_states=int(settings.get("verification_max_states", 5000)),
            max_points_per_feature=int(settings.get("verification_points_per_feature", 9)),
        ),
        FeatureResponsivenessScorer(n_samples=int(settings.get("frs_samples", 48))),
        ExecutionResponsivenessControl(n_samples=int(settings.get("execution_robustness_samples", 32))),
        RandomScorer(),
    ]
    if methods is None:
        return scorers
    # The authors' ReachML scorer is an opt-in publication dependency.  It is
    # never pulled into ordinary/demo runs by a default list.
    if "reachml_responsiveness_official" in set(methods):
        scorers.append(ReachMLOfficialResponsivenessScorer(n_samples=int(settings.get("reachml_responsiveness_samples", 100))))
    wanted=set(methods)
    unknown=wanted-{s.name for s in scorers}
    if unknown:
        raise ValueError(f"Unknown baseline methods: {sorted(unknown)}")
    return [s for s in scorers if s.name in wanted]


class ReachMLOfficialResponsivenessScorer(GateScorer):
    """Official ReachML responsiveness computation with candidate-release mapping.

    The responsiveness values are computed by the authors' ``reachml`` package,
    pinned in ``configs/publication_dependency_lock.yaml``.  This project only
    maps the official per-feature scores to a lower-is-safer candidate score by
    taking the maximum responsiveness among the features the candidate asks the
    subject to change.  That mapping is ours and is reported as such.
    """
    name = "reachml_responsiveness_official"
    publication = "Cheon et al., ICLR 2025"
    adaptation = "official ReachML feature responsiveness + explicit changed-feature candidate-release mapping"
    provenance = {
        "package": "reachml",
        "version": "0.2.0a1",
        "repository": "https://github.com/ustunb/reachml",
        "revision": "d8cf19f9ce098446acda27b5f10b3faaeb25c5b9",
        "wheel_sha256": "04e38fde936097462a93a8d04d8986adafb3b47f3f16414ac7c189f25f523675",
    }

    def __init__(self, n_samples: int = 100):
        if int(n_samples) < 1:
            raise ValueError("n_samples must be positive")
        self.n_samples = int(n_samples)
        self._scorer = None
        self._feature_names: list[str] | None = None
        self._package_version: str | None = None

    def fit(self, X, y, model, context):
        import importlib
        import importlib.metadata
        import pandas as pd
        try:
            reachml = importlib.import_module("reachml")
        except ImportError as error:
            raise RuntimeError(
                "Publication baseline reachml is required. Install the pinned "
                "reachml==0.2.0a1 package before running configs/full.yaml."
            ) from error
        try:
            version = importlib.metadata.version("reachml")
        except Exception:
            version = getattr(reachml, "__version__", None)
        expected = self.provenance["version"]
        if version is not None and str(version) != expected:
            raise RuntimeError(f"reachml version mismatch: required {expected}, found {version}")
        self._package_version = None if version is None else str(version)
        X = np.asarray(X, dtype=float)
        names = [str(c.name) for c in context.constraints]
        frame = pd.DataFrame(X, columns=names)
        action_set = reachml.ActionSet(frame)
        for j, constraint in enumerate(context.constraints):
            element = action_set[names[j]]
            # ReachML infers variable type from the finite fitting sample. That
            # is unsafe for empirical continuous features whose predictor-train
            # values happen to be integer-valued (Wine ``magnesium`` is the
            # concrete failure: 51 training rows make ReachML infer an integer
            # grid although the SAA ActionContext declares no discrete step).
            # Use the experiment's action schema as the source of truth.  This
            # uses predictor-train-derived context only and does not inspect any
            # calibration/test value or label.
            if constraint.step is None and bool(getattr(element, "discrete", False)):
                action_element = importlib.import_module("reachml.action_element")
                element = action_element.FloatActionElement(
                    name=names[j],
                    lb=float(constraint.lower),
                    ub=float(constraint.upper),
                )
                action_set[names[j]] = element
            element.actionable = bool(constraint.mutable)
            element.lb = float(constraint.lower)
            element.ub = float(constraint.upper)
            element.step_direction = {"any": 0, "increase": 1, "decrease": -1}[constraint.direction]
            # ReachML step_lb/step_ub are maximum signed move magnitudes, not
            # discretization steps. Global ActionContext bounds carry the limits.
            # The ActionSet step bounds are signed changes. To make the global
            # absolute ActionContext interval [lower, upper] reachable from every
            # factual value observed in predictor_train, use the worst-case
            # displacement across the fitted sample.
            element.step_lb = float(constraint.lower - np.max(X[:, j]))
            element.step_ub = float(constraint.upper - np.min(X[:, j]))
        self._scorer = reachml.ResponsivenessScorer(action_set, method="sample")
        self._feature_names = names
        return self

    def score(self, candidates, *, model, context, rng):
        scores, _ = self.score_with_details(candidates, model=model, context=context, rng=rng)
        return scores

    def score_with_details(self, candidates, *, model, context, rng):
        """Return (candidate scores, raw official responsiveness matrix).

        The raw matrix has one row per candidate and one column per feature and
        is exactly the value returned by the authors' ``ResponsivenessScorer``.
        The candidate score uses the original ``max`` aggregation over directly
        changed features (see :func:`reachml_aggregate`).  Returning the matrix
        lets the pipeline persist it and evaluate alternative aggregations
        without additional ReachML calls (R1.6).
        """
        if self._scorer is None or self._feature_names is None:
            raise RuntimeError("ReachMLOfficialResponsivenessScorer is not fitted")
        if not candidates:
            return np.empty(0, dtype=float), np.empty((0, len(self._feature_names)), dtype=float)
        import pandas as pd
        X = np.vstack([c.original for c in candidates])
        frame = pd.DataFrame(X, columns=self._feature_names)
        # ReachML uses its own sampler; seed NumPy's legacy RNG inside an isolated
        # save/restore boundary so repeated experiment seeds remain reproducible.
        state = np.random.get_state()
        try:
            np.random.seed(int(rng.integers(0, 2**31 - 1)))
            response = np.asarray(self._scorer(frame, model, n=self.n_samples), dtype=float)
        finally:
            np.random.set_state(state)
        if response.shape != X.shape:
            raise RuntimeError(f"Unexpected ReachML responsiveness shape {response.shape}; expected {X.shape}")
        if not np.all(np.isfinite(response)):
            raise RuntimeError("ReachML responsiveness returned non-finite values")
        masks = np.vstack([c.action_mask for c in candidates])
        out = reachml_aggregate(response, masks, np.vstack([np.abs(c.action_delta) for c in candidates]), "max")
        return out, response


REACHML_AGGREGATIONS: tuple[str, ...] = ("max", "mean", "min", "wmean", "noisyor", "product")


def reachml_aggregate(response: np.ndarray, action_mask: np.ndarray, abs_action_delta: np.ndarray, how: str) -> np.ndarray:
    """Map ReachML feature responsiveness to a lower-is-safer candidate score.

    Let C be the set of features the candidate changes directly (action mask)
    and r_j in [0,1] the official ReachML responsiveness of feature j for the
    factual point.  The candidate score is ``1 - agg({r_j : j in C})`` and
    ``1`` when C is empty (no actionable change => least safe).  Supported
    aggregations: ``max`` (v0.3.4 mapping), ``mean``, ``min``, ``wmean``
    (sum_j |d_j| r_j / sum_j |d_j| with d the direct action change; plain mean
    if all |d_j| are zero), ``noisyor`` (1 - prod_j (1 - r_j)) and ``product``
    (prod_j r_j).
    """
    R = np.clip(np.asarray(response, dtype=float), 0.0, 1.0)
    M = np.asarray(action_mask, dtype=bool)
    D = np.abs(np.asarray(abs_action_delta, dtype=float))
    if R.ndim != 2 or M.shape != R.shape or D.shape != R.shape:
        raise ValueError("response, action_mask and abs_action_delta must share one 2-D shape")
    if how not in REACHML_AGGREGATIONS:
        raise ValueError(f"Unknown ReachML aggregation: {how}")
    out = np.ones(R.shape[0], dtype=float)
    for i in range(R.shape[0]):
        idx = np.flatnonzero(M[i])
        if idx.size == 0:
            continue
        r = R[i, idx]
        if how == "max":
            value = float(np.max(r))
        elif how == "mean":
            value = float(np.mean(r))
        elif how == "min":
            value = float(np.min(r))
        elif how == "wmean":
            w = D[i, idx]
            value = float(np.sum(w * r) / np.sum(w)) if np.sum(w) > 0 else float(np.mean(r))
        elif how == "noisyor":
            value = float(1.0 - np.prod(1.0 - r))
        else:
            value = float(np.prod(r))
        out[i] = 1.0 - float(np.clip(value, 0.0, 1.0))
    return out
