"""EigenScore: log-mean of covariance singular values of K response embeddings."""

from __future__ import annotations

from typing import Optional

import torch

from src.generation.hidden_states import response_embedding_from_hidden_states
from src.scoring.base import BaseScorer


class EigenScore(BaseScorer):
    name = "eigenscore"

    def __init__(self, alpha: float = 1e-3, layer: Optional[int] = None, timestep: str = "auto"):
        self.alpha = alpha
        self.layer = layer
        self.timestep = timestep

    def score(
        self,
        *,
        hidden_states_per_sample,
        ids_per_sample,
        scores_per_sample=None,
    ) -> tuple[float, dict]:
        if hidden_states_per_sample is None:
            raise ValueError("EigenScore requires hidden states.")

        embeddings = []
        steps, token_counts = [], []
        for hs, ids in zip(hidden_states_per_sample, ids_per_sample):
            emb, step, n = response_embedding_from_hidden_states(
                hs, ids, layer=self.layer, timestep=self.timestep
            )
            embeddings.append(emb)
            steps.append(int(step))
            token_counts.append(int(n))

        x = torch.stack(embeddings)  # [K, hidden]
        if x.shape[0] < 3:
            raise ValueError("Use K >= 3 for a useful covariance estimate.")

        cov = torch.cov(x) + self.alpha * torch.eye(x.shape[1] - 1)
        # Note: torch.cov on [K, D] returns a D x D matrix. K << D means
        # most of the spectrum is ~0, but the K nonzero eigenvalues carry
        # the signal — same as the authors' implementation.
        singular = torch.linalg.svdvals(cov)
        score = float(torch.mean(torch.log10(singular)).item())

        return score, {
            "singular_values": singular.cpu().numpy(),
            "selected_steps": steps,
            "num_tokens": token_counts,
            "layer": self.layer,
        }
