"""Abstract scorer interface for hallucination signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch


class BaseScorer(ABC):
    name: str = "base"
    requires_hidden_states: bool = True
    requires_scores: bool = False
    requires_embeddings: bool = False  # if True, sampler must pre-extract

    @abstractmethod
    def score(
        self,
        *,
        embeddings_per_sample: Optional[list[torch.Tensor]] = None,
        hidden_states_per_sample: Optional[list] = None,
        ids_per_sample: Optional[list[torch.Tensor]] = None,
        scores_per_sample: Optional[list[torch.Tensor]] = None,
    ) -> tuple[float, dict]:
        """Higher score = higher hallucination risk. Returns (score, diagnostics)."""
        raise NotImplementedError
