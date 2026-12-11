"""Output-level uncertainty baselines (token entropy, sequence log-prob).

These are the RQ3 baselines from the proposal. Self-consistency needs its
own multi-sample loop and lives in the pipeline, since it changes the
generation protocol rather than being a per-question aggregation.
"""

from __future__ import annotations

from typing import Optional

import torch

from src.scoring.base import BaseScorer


def _scores_to_logprobs(scores: torch.Tensor) -> torch.Tensor:
    """scores: [num_steps, vocab] of raw logits -> log-probs [num_steps, vocab]."""
    return torch.log_softmax(scores.float(), dim=-1)


def _sequence_logprob(scores: torch.Tensor, ids: torch.Tensor) -> float:
    logprobs = _scores_to_logprobs(scores)
    n = min(logprobs.shape[0], ids.shape[0])
    if n == 0:
        return 0.0
    picked = logprobs[torch.arange(n), ids[:n].long()]
    return float(picked.sum().item())


def _token_entropy(scores: torch.Tensor) -> torch.Tensor:
    """Per-step Shannon entropy of the softmax distribution."""
    logprobs = _scores_to_logprobs(scores)
    return -(logprobs.exp() * logprobs).sum(dim=-1)


class SequenceLogProbability(BaseScorer):
    """Negative sequence log-probability: lower likelihood -> more hallucination."""

    name = "sequence_logprob"
    requires_scores = True
    requires_hidden_states = False
    requires_embeddings = False

    def score(self, *, hidden_states_per_sample, ids_per_sample, scores_per_sample=None):
        if scores_per_sample is None:
            raise ValueError(
                "SequenceLogProbability requires `return_scores=True` in generation."
            )
        logprobs = [
            _sequence_logprob(s, ids) for s, ids in zip(scores_per_sample, ids_per_sample)
        ]
        avg = float(-sum(logprobs) / len(logprobs))
        return avg, {
            "per_sample_logprob": logprobs,
            "per_sample_neg_logprob": [-x for x in logprobs],
        }


class TokenEntropy(BaseScorer):
    """Mean per-step token entropy along generated tokens."""

    name = "token_entropy"
    requires_hidden_states = False
    requires_scores = True
    requires_embeddings = False

    def score(self, *, hidden_states_per_sample, ids_per_sample, scores_per_sample=None):
        if scores_per_sample is None:
            raise ValueError("TokenEntropy requires `return_scores=True` in generation.")
        means = []
        for s, ids in zip(scores_per_sample, ids_per_sample):
            n = min(s.shape[0], ids.shape[0])
            if n == 0:
                means.append(0.0)
                continue
            ent = _token_entropy(s[:n])
            means.append(float(ent.mean().item()))
        avg = float(sum(means) / len(means))
        return avg, {"per_sample_mean_entropy": means}
