from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from ..models import BinaryModel
from ..types import ActionContext, CandidateRecourse


class RecourseGenerator(ABC):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray, model: BinaryModel, context: ActionContext) -> "RecourseGenerator":
        return self

    @abstractmethod
    def generate(
        self,
        x: np.ndarray,
        *,
        model: BinaryModel,
        context: ActionContext,
        target_class: int,
        rng: np.random.Generator,
        instance_id: str,
    ) -> CandidateRecourse:
        raise NotImplementedError
