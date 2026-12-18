"""Typed configuration objects loaded from YAML with defaults merging."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import yaml


# ----------------------------------------------------------------------
# YAML loader with `defaults:` support
# ----------------------------------------------------------------------

def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_defaults(raw: dict, config_dir: str) -> dict:
    """Resolve the `defaults:` chain (relative paths), deepest first."""
    defaults_path = raw.pop("defaults", None)
    if defaults_path is None:
        return raw

    base_path = os.path.normpath(os.path.join(config_dir, defaults_path))
    base_raw = _load_yaml(base_path)
    base = _resolve_defaults(base_raw, os.path.dirname(base_path))
    return _deep_merge(base, raw)


# ----------------------------------------------------------------------
# Dataclasses
# ----------------------------------------------------------------------

@dataclass
class ExperimentSettings:
    name: str
    run_dir: Optional[str] = None
    base_out_dir: str = "./runs"
    seed: int = 2026

    def resolved_run_dir(self) -> str:
        return self.run_dir or os.path.join(self.base_out_dir, self.name)


@dataclass
class ModelSettings:
    model_id: str = "facebook/opt-6.7b"
    revision: Optional[str] = None  # HF branch, tag, or preferably an exact commit hash
    dtype: str = "float16"
    device_map: str = "auto"
    max_memory: Optional[dict] = None  # None lets Accelerate detect available memory
    offload_folder: str = "./offload"


@dataclass
class DataSettings:
    dataset_id: str = "stanfordnlp/coqa"
    split: str = "validation"
    n_examples: Optional[int] = None
    prompt_template: str = "story_question_answer"


@dataclass
class GenerationSettings:
    mode: str = "batched"  # "batched" | "sequential"
    k_generations: int = 10
    max_new_tokens: int = 256
    temperature: float = 0.5
    top_p: float = 0.99
    top_k: int = 5
    early_stopping: bool = True
    bad_words_framing: bool = True
    return_scores: bool = False  # populate logits for output-level scorers


@dataclass
class ScoringSettings:
    method: str = "eigenscore"  # "eigenscore" | "token_entropy" | "sequence_logprob" | "llm_check"
    alpha: float = 1e-3
    layer: Optional[int] = None  # None -> middle layer
    timestep: str = "auto"  # "auto" -> num_tokens - 2


@dataclass
class FeatureClippingSettings:
    enabled: bool = True
    memory_bank_size: int = 3000
    percentile: float = 0.2  # per-tail, in percent
    target_layer: str = "model.decoder.layers[-2]"
    bounds_refresh_interval: int = 16

    def __post_init__(self) -> None:
        if self.memory_bank_size < 1:
            raise ValueError("feature_clipping.memory_bank_size must be >= 1")
        if not 0.0 < self.percentile < 50.0:
            raise ValueError("feature_clipping.percentile must be in (0, 50)")
        if self.bounds_refresh_interval < 1:
            raise ValueError(
                "feature_clipping.bounds_refresh_interval must be >= 1"
            )


@dataclass
class CorrectnessSettings:
    rouge_l_threshold: float = 0.5
    semantic_threshold: float = 0.9
    semantic_model: str = "sentence-transformers/nli-roberta-large"


@dataclass
class CheckpointingSettings:
    every_n_questions: int = 25


@dataclass
class ExperimentConfig:
    experiment: ExperimentSettings
    model: ModelSettings
    data: DataSettings
    generation: GenerationSettings
    scoring: ScoringSettings
    feature_clipping: FeatureClippingSettings
    correctness: CorrectnessSettings
    checkpointing: CheckpointingSettings

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# Public loader
# ----------------------------------------------------------------------

def load_config(path: str) -> ExperimentConfig:
    """Load a YAML config file, resolving `defaults:` recursively."""
    path = os.path.abspath(path)
    raw = _resolve_defaults(_load_yaml(path), os.path.dirname(path))

    def _section(name: str, cls: Any) -> Any:
        return cls(**raw[name]) if name in raw else cls()

    return ExperimentConfig(
        experiment=_section("experiment", ExperimentSettings),
        model=_section("model", ModelSettings),
        data=_section("data", DataSettings),
        generation=_section("generation", GenerationSettings),
        scoring=_section("scoring", ScoringSettings),
        feature_clipping=_section("feature_clipping", FeatureClippingSettings),
        correctness=_section("correctness", CorrectnessSettings),
        checkpointing=_section("checkpointing", CheckpointingSettings),
    )
