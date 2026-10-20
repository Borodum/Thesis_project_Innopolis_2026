"""EigenScore: log-mean of covariance singular values of K response embeddings."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from src.generation.hidden_states import response_embedding_from_hidden_states
from src.scoring.base import BaseScorer


def eigenscore_from_embeddings(
    embeddings: torch.Tensor, alpha: float = 1e-3
) -> tuple[float, np.ndarray]:
    """embeddings: [K, hidden_dim]. Returns (score, singular_values)."""
    x = embeddings.float()
    if x.ndim != 2:
        raise ValueError("embeddings must be [K, hidden_dim].")
    if x.shape[0] < 3:
        raise ValueError("Use K >= 3 for a useful covariance estimate.")

    cov = torch.cov(x)
    cov = cov + alpha * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    s = torch.linalg.svdvals(cov)
    score = float(torch.mean(torch.log10(s)).item())
    return score, s.cpu().numpy()


class EigenScore(BaseScorer):
    name = "eigenscore"
    requires_scores = False
    requires_hidden_states = True

    def __init__(self, alpha: float = 1e-3, layer: Optional[int] = None,
                 timestep: str = "auto"):
        self.alpha = alpha
        self.layer = layer
        self.timestep = timestep

    def score(self, *, hidden_states_per_sample, ids_per_sample, scores_per_sample=None):
        if hidden_states_per_sample is None:
            raise ValueError("EigenScore requires hidden states.")

        embeddings, steps, counts = [], [], []
        for hs, ids in zip(hidden_states_per_sample, ids_per_sample):
            emb, step, n = response_embedding_from_hidden_states(
                hs, ids, layer=self.layer, timestep=self.timestep,
            )
            embeddings.append(emb)
            steps.append(int(step))
            counts.append(int(n))

        score, singular = eigenscore_from_embeddings(torch.stack(embeddings), self.alpha)
        return score, {
            "singular_values": singular,
            "selected_steps": steps,
            "num_tokens": counts,
            "layer": self.layer,
        }
