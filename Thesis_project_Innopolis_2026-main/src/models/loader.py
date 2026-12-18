"""Hugging Face model and tokenizer loading with pinned revisions/offload config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from src.config import ModelSettings


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _normalize_max_memory(max_memory: Optional[dict]) -> Optional[dict]:
    """Convert numeric YAML device keys (often strings) to integer IDs."""
    if not max_memory:
        return None
    normalized = {}
    for key, value in max_memory.items():
        if isinstance(key, str) and key.isdecimal():
            key = int(key)
        normalized[key] = value
    return normalized


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: torch.device
    revision: Optional[str] = None


def load_model(settings: ModelSettings) -> LoadedModel:
    """Load tokenizer and model from the same resolved Hugging Face commit.

    Resolving AutoConfig first makes an unpinned run reproducible: once the
    repository branch/tag resolves to a commit, both tokenizer and weights are
    loaded from that exact commit rather than resolving ``main`` independently.
    """
    try:
        dtype = _DTYPE_MAP[settings.dtype]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported model dtype {settings.dtype!r}; "
            f"choose one of {sorted(_DTYPE_MAP)}."
        ) from exc

    # Import lazily so CPU-only unit tests and non-model tooling can import the
    # package without needing Transformers installed.
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise ImportError(
            "Loading a Hugging Face model requires transformers. "
            "Install the project requirements first."
        ) from exc

    hf_config = AutoConfig.from_pretrained(
        settings.model_id, revision=settings.revision
    )
    resolved_revision = (
        getattr(hf_config, "_commit_hash", None) or settings.revision
    )
    revision_kwargs = (
        {"revision": resolved_revision} if resolved_revision is not None else {}
    )

    tokenizer = AutoTokenizer.from_pretrained(
        settings.model_id, use_fast=False, **revision_kwargs
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        settings.model_id,
        config=hf_config,
        torch_dtype=dtype,
        device_map=settings.device_map,
        max_memory=_normalize_max_memory(settings.max_memory),
        offload_folder=settings.offload_folder,
        low_cpu_mem_usage=True,
        **revision_kwargs,
    )
    model.eval()

    # Prefer the model config's resolved immutable hash where available.
    actual_revision = (
        getattr(getattr(model, "config", None), "_commit_hash", None)
        or resolved_revision
    )

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        revision=actual_revision,
    )
