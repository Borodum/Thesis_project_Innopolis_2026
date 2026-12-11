"""EigenScore: log-mean of the regularized Gram matrix spectrum."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from src.generation.hidden_states import response_embedding_from_hidden_states
from src.scoring.base import BaseScorer


def eigenscore_from_embeddings(
    embeddings: torch.Tensor, alpha: float = 1e-3
) -> tuple[float, np.ndarray]:
    """embeddings: [K, hidden_dim]. Returns (score, singular_values).

    Follows the authors' `metric.py` / paper convention: the covariance of
    the K embeddings is formed so that the Gram matrix is [K, K], not
    [hidden_dim, hidden_dim]. This matches `torch.cov(X)` for X of shape
    [K, d] (torch.cov treats rows as variables).
    """
    x = embeddings.float()
    if x.ndim != 2:
        raise ValueError("embeddings must be [K, hidden_dim].")
    if x.shape[0] < 3:
        raise ValueError("Use K >= 3 for a useful covariance estimate.")

    cov = torch.cov(x)                          # [K, K]
    cov = cov + alpha * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    s = torch.linalg.svdvals(cov)
    score = float(torch.mean(torch.log10(s)).item())
    return score, s.cpu().numpy()


class EigenScore(BaseScorer):
    name = "eigenscore"
    requires_hidden_states = True
    requires_scores = False
    requires_embeddings = True

    def __init__(self, alpha: float = 1e-3, layer: Optional[int] = None,
                 timestep: str = "auto"):
        self.alpha = alpha
        self.layer = layer
        self.timestep = timestep

    def score(
        self,
        *,
        embeddings_per_sample=None,
        hidden_states_per_sample=None,
        ids_per_sample=None,
        scores_per_sample=None,
    ) -> tuple[float, dict]:
        if embeddings_per_sample is not None:
            emb_stack = torch.stack(embeddings_per_sample)
            diagnostics = {"source": "precomputed_embeddings", "layer": self.layer}
        else:
            if hidden_states_per_sample is None or ids_per_sample is None:
                raise ValueError(
                    "EigenScore needs either embeddings_per_sample or "
                    "hidden_states_per_sample + ids_per_sample."
                )
            embeddings, steps, counts = [], [], []
            for hs, ids in zip(hidden_states_per_sample, ids_per_sample):
                emb, step, n = response_embedding_from_hidden_states(
                    hs, ids, layer=self.layer, timestep=self.timestep,
                )
                embeddings.append(emb)
                steps.append(int(step))
                counts.append(int(n))
            emb_stack = torch.stack(embeddings)
            diagnostics = {
                "source": "hidden_states",
                "selected_steps": steps,
                "num_tokens": counts,
                "layer": self.layer,
            }

        score, singular = eigenscore_from_embeddings(emb_stack, self.alpha)
        diagnostics["singular_values"] = singular
        return score, diagnostics
