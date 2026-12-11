"""Hugging Face model and tokenizer loading with dtype/offload config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import ModelSettings


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: torch.device


def load_model(settings: ModelSettings) -> LoadedModel:
    dtype = _DTYPE_MAP[settings.dtype]
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        settings.model_id,
        torch_dtype=dtype,
        device_map=settings.device_map,
        max_memory=settings.max_memory if settings.max_memory else None,
        offload_folder=settings.offload_folder,
        low_cpu_mem_usage=True,
    )
    model.eval()

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
