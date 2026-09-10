from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any
import numpy as np

from .base import RecourseGenerator
from ..types import ActionContext, CandidateRecourse


@dataclass
class ExternalRecourseAdapter(RecourseGenerator):
    """Adapter for third-party peer-reviewed recourse implementations.

    The caller provides a function with a stable local contract. This project
    does not relabel an approximate reimplementation as FACE/CARE/iCARMA/etc.
    Exact external reproductions can be wired through this adapter and recorded
    in the manifest with package/version/commit metadata.
    """

    name: str
    generate_fn: Callable[..., Any]
    fit_fn: Callable[..., Any] | None = None
    provenance: dict[str, Any] | None = None

    def fit(self, X, y, model, context):
        if self.fit_fn is not None:
            self.fit_fn(X=X, y=y, model=model, context=context)
        return self

    def generate(self, x, *, model, context, target_class, rng, instance_id):
        result = self.generate_fn(
            x=np.asarray(x, dtype=float).copy(),
            model=model,
            context=context,
            target_class=target_class,
            rng=rng,
        )
        intervention=None
        metadata={"external_provenance": dict(self.provenance or {})}
        if isinstance(result, CandidateRecourse):
            proposal=np.asarray(result.proposed,dtype=float)
            intervention=result.intervention_dict()
            metadata={**dict(result.metadata), **metadata}
        elif isinstance(result, dict) and "proposed" in result:
            proposal=np.asarray(result["proposed"],dtype=float)
            intervention=result.get("intervention")
        else:
            proposal=np.asarray(result,dtype=float)
        return CandidateRecourse(
            original=np.asarray(x, dtype=float),
            proposed=proposal,
            target_class=target_class,
            generator=self.name,
            instance_id=instance_id,
            metadata=metadata,
            intervention=intervention,
        )
