"""Extract per-sample response embeddings from `output.hidden_states`."""

from __future__ import annotations

from typing import Optional, Sequence

import torch


def response_embedding_from_hidden_states(
    hidden_states: Sequence[Sequence[torch.Tensor]],
    generated_ids: torch.Tensor,
    layer: Optional[int] = None,
    timestep: str = "auto",
) -> tuple[torch.Tensor, int, int]:
    """Return (embedding, selected_step, num_tokens) for ONE sample.

    Args:
        hidden_states: tuple over generation steps of tuples over layers,
            each tensor of shape [1, seq_len, hidden] (single-sample slice).
        generated_ids: 1-D CPU tensor of generated token IDs (EOS included).
        layer: transformer layer index; None -> middle layer (authors' default).
        timestep: "auto" -> num_tokens - 2 (authors' `metric.py` convention).
    """
    if not hidden_states:
        raise ValueError("Empty hidden_states.")

    if layer is None:
        layer = len(hidden_states[0]) // 2

    # Authors' get_num_tokens(): count ids > 2, add 1.
    num_tokens = int((generated_ids > 2).sum().item()) + 1
    step = num_tokens - 2 if timestep == "auto" else int(timestep)

    if not (-len(hidden_states) <= step < len(hidden_states)):
        raise IndexError(
            f"Invalid step {step}; available steps: {len(hidden_states)}, "
            f"num_tokens={num_tokens}, generated_length={len(generated_ids)}."
        )
    if not (0 <= layer < len(hidden_states[step])):
        raise IndexError(f"Invalid layer index: {layer}.")

    tensor = hidden_states[step][layer]
    # Batched mode: [batch, seq, hidden] -> take row 0 (already sliced) or [0].
    embedding = tensor[0, -1, :] if tensor.ndim == 3 else tensor[0, :]
    return embedding.detach().float().cpu(), step, num_tokens


def slice_batched_hidden_states(
    hidden_states: Sequence[Sequence[torch.Tensor]],
    sample_index: int,
) -> list[tuple[torch.Tensor, ...]]:
    """Convert batched hidden states into a per-sample list of views (cheap)."""
    # `hidden_states[step][layer]` has shape [batch, seq, hidden]. We keep
    # only the requested sample's slice; views share underlying storage.
    return [
        tuple(layer_tensor[sample_index : sample_index + 1] for layer_tensor in step)
        for step in hidden_states
    ]
