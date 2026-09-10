from __future__ import annotations

"""Strict adapters for exact third-party paper implementations.

An adapter is considered claimable in scientific output only when provenance contains
an immutable commit/version identifier and the caller-provided implementation executes.
No in-project approximation is silently relabelled as a published method.
"""

from dataclasses import dataclass
from typing import Any, Callable
import numpy as np

from .base import RecourseGenerator
from ..types import CandidateRecourse


@dataclass
class OfficialPaperRecourseAdapter(RecourseGenerator):
    name: str
    generate_fn: Callable[..., Any]
    provenance: dict[str, Any]
    fit_fn: Callable[..., Any] | None = None

    def __post_init__(self):
        required={"paper","repository","revision"}
        missing=required-set(self.provenance)
        if missing:
            raise ValueError(f"Official adapter requires immutable provenance fields: {sorted(missing)}")
        for field in sorted(required):
            if not str(self.provenance[field]).strip():
                raise ValueError(f"Official adapter provenance field {field!r} must be non-empty")
        revision=str(self.provenance["revision"]).strip()
        if revision.lower() in {"main","master","head","latest","current"}:
            raise ValueError("revision must be immutable; branch aliases are not accepted")

    def fit(self,X,y,model,context):
        if self.fit_fn is not None:
            self.fit_fn(X=np.asarray(X,float),y=np.asarray(y,int),model=model,context=context)
        return self

    def generate(self,x,*,model,context,target_class,rng,instance_id):
        result=self.generate_fn(x=np.asarray(x,float).copy(),model=model,context=context,target_class=target_class,rng=rng)
        if isinstance(result,CandidateRecourse):
            proposal=result.proposed
            intervention=result.intervention_dict()
            metadata={**dict(result.metadata), "official_provenance":dict(self.provenance)}
        elif isinstance(result,dict) and "proposed" in result:
            proposal=np.asarray(result["proposed"],float)
            intervention=result.get("intervention")
            metadata={"official_provenance":dict(self.provenance)}
        else:
            proposal=np.asarray(result,float)
            intervention=None
            metadata={"official_provenance":dict(self.provenance)}
        return CandidateRecourse(np.asarray(x,float),proposal,int(target_class),self.name,instance_id,metadata,intervention=intervention)


def _load_callable(path: str):
    """Load a local wrapper callable from ``module:attribute``."""
    import importlib
    if ":" not in str(path):
        raise ValueError("Callable path must use module:attribute syntax")
    module_name, attribute = str(path).split(":", 1)
    module = importlib.import_module(module_name)
    value = getattr(module, attribute, None)
    if not callable(value):
        raise TypeError(f"Configured callable is missing or not callable: {path}")
    return value


def load_official_paper_adapter(spec: dict[str, Any]) -> OfficialPaperRecourseAdapter:
    """Build a strict adapter from a YAML-safe plugin specification.

    The external wrapper remains responsible for translating the paper's own
    implementation/API to the common CandidateRecourse contract.  This loader
    makes the route executable from configuration while preserving immutable
    paper/repository/revision provenance.
    """
    raw=dict(spec)
    name=str(raw.get("name", "")).strip()
    if not name:
        raise ValueError("Official generator plugin requires a non-empty name")
    generate_path=str(raw.get("generate", "")).strip()
    if not generate_path:
        raise ValueError(f"Official generator {name!r} requires generate=module:function")
    fit_path=raw.get("fit")
    provenance=dict(raw.get("provenance", {}))
    return OfficialPaperRecourseAdapter(
        name=name,
        generate_fn=_load_callable(generate_path),
        fit_fn=_load_callable(str(fit_path)) if fit_path else None,
        provenance=provenance,
    )
