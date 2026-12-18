"""End-to-end experiment runner: data -> generation -> scoring -> metrics."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer

from src.checkpointing import CheckpointManager
from src.config import ExperimentConfig
from src.data import CoQAData, build_coqa_prompt, get_coqa_answer, load_coqa
from src.evaluation import CorrectnessEvaluator, evaluate_scorer
from src.generation import GenerationOutput, ResponseSampler
from src.models import install_feature_clipping, load_model
from src.scoring import EigenScore, SequenceLogProbability, TokenEntropy
from src.scoring.base import BaseScorer


# ----------------------------------------------------------------------
# Signature / serialization helpers
# ----------------------------------------------------------------------

_PATH_KEYS = {
    ("experiment", "run_dir"),
    ("experiment", "base_out_dir"),
    ("model", "offload_folder"),
}


def compute_run_signature(config: ExperimentConfig) -> str:
    """Stable SHA-256 over config, ignoring environment-specific paths."""
    payload = config.to_dict()
    for section, key in _PATH_KEYS:
        payload.get(section, {}).pop(key, None)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / torch artifacts to JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# ----------------------------------------------------------------------
# Scorer factory
# ----------------------------------------------------------------------

def _build_scorer(config: ExperimentConfig) -> BaseScorer:
    m = config.scoring.method
    if m == "eigenscore":
        return EigenScore(alpha=config.scoring.alpha,
                          layer=config.scoring.layer,
                          timestep=config.scoring.timestep)
    if m == "token_entropy":
        return TokenEntropy()
    if m == "sequence_logprob":
        return SequenceLogProbability()
    raise ValueError(f"Unknown scoring method: {m!r}")


def _collect_env_metadata(config: ExperimentConfig, loaded_model=None) -> dict:
    """Best-effort environment metadata, preferring the actually loaded model revision."""
    import importlib.metadata as md
    import platform
    import sys

    def _ver(name: str) -> Optional[str]:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    meta = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            "torch": _ver("torch"),
            "transformers": _ver("transformers"),
            "datasets": _ver("datasets"),
            "sentence-transformers": _ver("sentence-transformers"),
            "numpy": _ver("numpy"),
            "pandas": _ver("pandas"),
            "scikit-learn": _ver("scikit-learn"),
            "rouge-score": _ver("rouge-score"),
            "accelerate": _ver("accelerate"),
            "huggingface-hub": _ver("huggingface-hub"),
        },
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model": {
            "id": config.model.model_id,
            "revision": (
                getattr(loaded_model, "revision", None)
                or config.model.revision
            ),
        },
        "dataset": {
            "id": config.data.dataset_id,
            "split": config.data.split,
            "revision": None,
        },
    }

    # The hub lookup is best effort only; the run must still be usable offline.
    try:
        from huggingface_hub import dataset_info
        info = dataset_info(config.data.dataset_id)
        meta["dataset"]["revision"] = getattr(info, "sha", None)
    except Exception:
        pass
    return meta


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        # Sequential mode is intentionally restricted to a smoke test. It is
        # much slower than batched generation and must not accidentally process
        # all 7,983 CoQA pairs when n_examples is omitted or overridden.
        if config.generation.mode == "sequential":
            if config.data.n_examples is None:
                config.data.n_examples = 100
            elif config.data.n_examples > 100:
                raise ValueError(
                    "Sequential mode is reserved for smoke tests with at most "
                    "100 QA pairs. Use the batched config for a full run."
                )
        self.run_dir = config.experiment.resolved_run_dir()
        self._set_seed(config.experiment.seed)

        # Populated by setup().
        self.loaded = None
        self.data: Optional[CoQAData] = None
        self.sampler: Optional[ResponseSampler] = None
        self.scorer: Optional[BaseScorer] = None
        self.fc = None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def setup(self) -> None:
        cfg = self.config

        # 1. Model + tokenizer
        self.loaded = load_model(cfg.model)
        # Record the immutable commit actually used, even when the input
        # setting was a mutable branch/tag such as "main". This ensures that
        # run signatures and resumes refer to the exact loaded weights.
        if self.loaded.revision:
            cfg.model.revision = self.loaded.revision
        gen_cfg = self._build_generation_kwargs(self.loaded.tokenizer)

        # 2. Feature Clipping
        if cfg.feature_clipping.enabled:
            self.fc = install_feature_clipping(
                self.loaded.model,
                target_layer=cfg.feature_clipping.target_layer,
                hidden_size=int(self.loaded.model.config.hidden_size),
                capacity=cfg.feature_clipping.memory_bank_size,
                percentile=cfg.feature_clipping.percentile,
                bounds_refresh_interval=cfg.feature_clipping.bounds_refresh_interval,
            )
            print(
                f"[FC] installed on {cfg.feature_clipping.target_layer} "
                f"(N={cfg.feature_clipping.memory_bank_size}, "
                f"p={cfg.feature_clipping.percentile}%, "
                f"refresh={cfg.feature_clipping.bounds_refresh_interval})"
            )

        # 3. Scorer (may enable output scores)
        self.scorer = _build_scorer(cfg)
        cfg.generation.return_scores = getattr(self.scorer, "requires_scores", False)

        # 4. Sampler
        embedding_layer = None
        embedding_timestep = cfg.scoring.timestep
        if getattr(self.scorer, "requires_embeddings", False):
            n_decoder_layers = int(self.loaded.model.config.num_hidden_layers)
            # The original code uses len(hidden_states[0]) // 2. HF's tuple
            # includes the embedding output at index 0, so OPT-6.7B selects 16.
            embedding_layer = (
                int(cfg.scoring.layer)
                if cfg.scoring.layer is not None
                else (n_decoder_layers + 1) // 2
            )
            if not 1 <= embedding_layer <= n_decoder_layers:
                raise ValueError(
                    f"scoring.layer must be in [1, {n_decoder_layers}], got {embedding_layer}."
                )
            if hasattr(self.scorer, "layer"):
                self.scorer.layer = embedding_layer
        
        self.sampler = ResponseSampler(
            model=self.loaded.model,
            tokenizer=self.loaded.tokenizer,
            settings=cfg.generation,
            generation_kwargs=gen_cfg,
            embedding_layer=embedding_layer,
            embedding_timestep=embedding_timestep,
        )

        # 5. Data
        self.data = load_coqa(
            dataset_id=cfg.data.dataset_id,
            split=cfg.data.split,
            n_examples=cfg.data.n_examples,
        )
        print(f"[Data] {self.data.n_stories} stories, {self.data.n_pairs} QA pairs.")

    def run(self, resume: bool = True) -> pd.DataFrame:
        if self.loaded is None:
            self.setup()

        cfg = self.config
        run_name = cfg.experiment.name
        signature = compute_run_signature(cfg)

        cm = CheckpointManager(self.run_dir, run_name, signature, feature_clipper=self.fc, seed=cfg.experiment.seed)
        self._verify_or_write_config(cm, signature)

        state = cm.load_or_init() if resume else self._fresh_state(cm)
        records = dict(state.records_by_id)
        last_qid = state.last_question_id
        old_state_file = state.old_state_file

        if resume and records:
            print(f"[Resume] {len(records)} completed, last={last_qid}.")

        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        pending = 0
        result_file = open(cm.results_path, "ab")
        t0 = time.time()

        try:
            for story_idx, turn_idx in self.data.qa_pairs:
                qid = f"{story_idx}_{turn_idx}"
                if qid in records:
                    continue

                record = self._run_question(
                    self.data.story(story_idx), qid, turn_idx, rouge,
                )
                record["_run_signature"] = signature

                result_file.write(
                    (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    .encode("utf-8")
                )
                result_file.flush()

                records[qid] = record
                last_qid = qid
                pending += 1
                done = len(records)

                if done % 10 == 0 or done == len(self.data.qa_pairs):
                    elapsed = time.time() - t0
                    print(
                        f"[{done}/{len(self.data.qa_pairs)}] {qid} | "
                        f"{self.scorer.name}={record['score']:.4f} | "
                        f"greedy ROUGE-L={record['greedy_rougeL']:.3f} | "
                        f"elapsed={elapsed/60:.1f} min"
                    )

                if pending >= cfg.checkpointing.every_n_questions:
                    old_state_file = cm.save(
                        result_file, done, last_qid, old_state_file,
                    )
                    pending = 0
                    print(f"[Checkpoint] {done} questions saved.")

            if pending > 0 or not os.path.exists(cm.meta_path):
                cm.save(result_file, len(records), last_qid, old_state_file)
        finally:
            result_file.close()

        # Reconstruct DataFrame in dataset order.
        ordered_ids = [f"{s}_{t}" for s, t in self.data.qa_pairs]
        df = pd.DataFrame([records[q] for q in ordered_ids if q in records])

        df = self._finalize(df)
        self._export(df, cm, signature)
        return df

    # ------------------------------------------------------------------
    # Per-question step
    # ------------------------------------------------------------------

    def _run_question(
        self, example: Dict, question_id: str, turn_idx: int, rouge
    ) -> Dict:
        if self.fc is not None:
            self.fc.begin_question()

        prompt = build_coqa_prompt(example, turn_idx)
        reference = get_coqa_answer(example, turn_idx)

        greedy = self.sampler.sample_greedy(prompt)
        greedy_rouge = rouge.score(reference, greedy)["rougeL"].fmeasure

        out: GenerationOutput = self.sampler.sample(prompt)
        if getattr(self.scorer, "requires_embeddings", False):
            if out.embeddings_per_sample is None:
                raise RuntimeError(
                    "The selected scorer requires precomputed embeddings, but the sampler "
                    "returned none. Check scoring.layer and sampler configuration."
                )
            expected_embeddings = self.config.generation.k_generations
            if len(out.embeddings_per_sample) != expected_embeddings:
                raise RuntimeError(
                    f"Expected {expected_embeddings} embeddings, "
                    f"received {len(out.embeddings_per_sample)}."
                )

        score, diag = self.scorer.score(
            embeddings_per_sample=out.embeddings_per_sample,
            hidden_states_per_sample=out.hidden_states_per_sample,
            ids_per_sample=out.ids_per_sample,
            scores_per_sample=out.scores_per_sample,
        )
        if out.selected_steps is not None:
            diag["selected_steps"] = out.selected_steps
        if out.num_tokens is not None:
            diag["num_tokens"] = out.num_tokens

        sample_rouge = [
            rouge.score(reference, t)["rougeL"].fmeasure for t in out.texts
        ]

        # Free per-sample hidden states.
        del out.embeddings_per_sample, out.hidden_states_per_sample, out.scores_per_sample
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "question_id": question_id,
            "story_idx": int(question_id.split("_")[0]),
            "turn_idx": int(turn_idx),
            "prompt": prompt,
            "reference": reference,
            "greedy_answer": greedy,
            "greedy_rougeL": float(greedy_rouge),
            "correct_rouge": int(greedy_rouge > self.config.correctness.rouge_l_threshold),
            "score": float(score),
            "score_name": self.scorer.name,
            "score_diagnostics": _jsonable(diag),
            "mean_sample_rougeL": float(np.mean(sample_rouge)),
            "max_sample_rougeL": float(np.max(sample_rouge)),
            "responses": out.texts,
            "sample_rougeL": [float(x) for x in sample_rouge],
            "sample_generated_lengths": [int(len(ids)) for ids in out.ids_per_sample],
            "stop_reasons": out.stop_reasons,
            "n_generations": int(len(out.texts)),
            "fc_bank_size_after_question": int(self.fc.size) if self.fc else 0,
        }

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def _finalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            return df

        evaluator = CorrectnessEvaluator(
            rouge_l_threshold=self.config.correctness.rouge_l_threshold,
            semantic_threshold=self.config.correctness.semantic_threshold,
            semantic_model=(
                self.config.correctness.semantic_model
                if self.config.correctness.semantic_model else None
            ),
        )
        result = evaluator.score(
            predictions=df["greedy_answer"].tolist(),
            references=df["reference"].tolist(),
            compute_semantic=bool(self.config.correctness.semantic_model),
        )
        df["greedy_rougeL"] = result.rougeL
        df["correct_rouge"] = result.correct_rouge
        if result.similarity is not None:
            df["greedy_similarity"] = result.similarity
            df["correct_semantic"] = result.correct_semantic
        return df

    def _export(self, df: pd.DataFrame, cm: CheckpointManager, signature: str) -> None:
        out = cm.out_dir
        summary_csv = os.path.join(out, "question_results_summary.csv")
        full_jsonl = os.path.join(out, "question_results_with_responses.jsonl")
        metrics_json = os.path.join(out, "final_metrics.json")

        df.to_json(full_jsonl, orient="records", lines=True, force_ascii=False)
        df.drop(columns=["responses"], errors="ignore").to_csv(summary_csv, index=False)

        metrics_rouge = evaluate_scorer(
            df["score"].to_numpy(),
            df["greedy_rougeL"].to_numpy(),
            df["correct_rouge"].to_numpy(),
        )
        metrics_out = {
            "scorer": self.scorer.name,
            "ROUGE_L": metrics_rouge.__dict__,
            "n_questions": int(len(df)),
            "run_signature": signature,
        }
        if "greedy_similarity" in df.columns:
            metrics_sem = evaluate_scorer(
                df["score"].to_numpy(),
                df["greedy_similarity"].to_numpy(),
                df["correct_semantic"].to_numpy(),
            )
            metrics_out["semantic_similarity"] = metrics_sem.__dict__

        with open(metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics_out, f, ensure_ascii=False, indent=2)

        print(f"[Export] Results written to {out}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _verify_or_write_config(self, cm: CheckpointManager, signature: str) -> None:
        if os.path.exists(cm.config_path):
            with open(cm.config_path, encoding="utf-8") as f:
                existing = json.load(f)
            if existing.get("run_signature") != signature:
                raise RuntimeError(
                    "run_config.json signature mismatch — refusing to mix runs. "
                    "Change experiment.name to start a fresh run."
                )
            return

        cm.write_config({
            **self.config.to_dict(),
            "run_signature": signature,
            "env": _collect_env_metadata(self.config, self.loaded),
        })

    def _fresh_state(self, cm: CheckpointManager):
        """Begin a fresh run so a crash cannot leave stale metadata pointing to a truncated JSONL."""
        from src.checkpointing.manager import ResumeState
        import glob

        old_state_files = []
        if os.path.exists(cm.meta_path):
            try:
                with open(cm.meta_path, encoding="utf-8") as f:
                    old_meta = json.load(f)
                if old_meta.get("state_file"):
                    old_state_files.append(old_meta["state_file"])
            except (OSError, json.JSONDecodeError):
                pass

        # First make the active commit pointer disappear atomically. If Colab
        # stops from this point onward, load_or_init() sees no commit and safely
        # truncates results rather than trusting a stale byte offset.
        if os.path.exists(cm.meta_path):
            resetting_meta = cm.meta_path + ".resetting"
            os.replace(cm.meta_path, resetting_meta)
        else:
            resetting_meta = None

        if os.path.exists(cm.results_path):
            with open(cm.results_path, "r+b") as f:
                f.truncate(0)
                f.flush()
                os.fsync(f.fileno())

        # Remove the state referenced by the old pointer and orphaned state files
        # belonging to this run. Ignore missing files, which is safe on reset.
        pattern = os.path.join(cm.out_dir, f"{cm.run_name}_state_*.pt*")
        for path in set(glob.glob(pattern)):
            try:
                os.remove(path)
            except OSError:
                pass
        for name in old_state_files:
            path = os.path.join(cm.out_dir, name)
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        if resetting_meta and os.path.exists(resetting_meta):
            os.remove(resetting_meta)

        # Also clear an incomplete atomic-write temp file if one exists.
        for path in (cm.meta_path + ".tmp", cm.config_path + ".tmp"):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

        if self.fc is not None:
            self.fc.reset()
        self._set_seed(self.config.experiment.seed)
        return ResumeState({}, 0, None, None)

    def _build_generation_kwargs(self, tokenizer) -> Dict:
        def first_tok(text: str) -> int:
            ids = tokenizer.encode(text, add_special_tokens=True)
            if not ids:
                raise ValueError(f"No tokens for {text!r}")
            if (
                tokenizer.bos_token_id is not None
                and len(ids) > 1
                and int(ids[0]) == int(tokenizer.bos_token_id)
            ):
                return int(ids[1])
            return int(ids[0])

        eos_ids = list(dict.fromkeys([
            first_tok("."),
            first_tok("\n"),
            int(tokenizer.eos_token_id),
        ]))
        framing = (
            ["Question:", " Question:", "\n", "Answer:", " Answer:", "Q:", " Q:"]
            if self.config.generation.bad_words_framing else []
        )
        bad_words = [[first_tok(t)] for t in framing]
        kwargs = {
            "eos_token_id": eos_ids,
            "pad_token_id": int(tokenizer.eos_token_id),
            "early_stopping": self.config.generation.early_stopping,
        }
        if bad_words:
            kwargs["bad_words_ids"] = bad_words
        return kwargs

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
