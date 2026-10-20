"""Abstract scorer interface for hallucination signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch


class BaseScorer(ABC):
    name: str = "base"
    requires_hidden_states: bool = True
    requires_scores: bool = False

    @abstractmethod
    def score(
        self,
        *,
        hidden_states_per_sample: Optional[list],
        ids_per_sample: list[torch.Tensor],
        scores_per_sample: Optional[list[torch.Tensor]] = None,
    ) -> tuple[float, dict]:
        """Return (scalar_score, diagnostics_dict).

        Higher score should indicate greater hallucination risk.
        """
        raise NotImplementedError
