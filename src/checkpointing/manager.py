"""Atomic JSONL + state checkpointing for resumable experiments."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def atomic_write_json(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


@dataclass
class ResumeState:
    records_by_id: Dict[str, dict]
    committed_offset: int
    old_state_file: Optional[str]
    last_question_id: Optional[str]


class CheckpointManager:
    """Manages {results.jsonl, checkpoint_meta.json, *_state_*.pt} triple."""

    def __init__(
        self,
        out_dir: str,
        run_name: str,
        run_signature: str,
        feature_clipper=None,
        seed: int = 2026
    ):
        self.out_dir = out_dir
        self.run_name = run_name
        self.signature = run_signature
        self.feature_clipper = feature_clipper
        self.seed = int(seed)

        os.makedirs(out_dir, exist_ok=True)
        self.results_path = os.path.join(out_dir, "question_results.jsonl")
        self.meta_path = os.path.join(out_dir, "checkpoint_meta.json")
        self.config_path = os.path.join(out_dir, "run_config.json")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_or_init(self) -> ResumeState:
        """Load a committed state, or start clean. Refuses config mismatch."""
        if not os.path.exists(self.meta_path):
            if os.path.exists(self.results_path):
                with open(self.results_path, "r+b") as f:
                    f.truncate(0)
            self._reset_rng_and_fc()
            return ResumeState({}, 0, None, None)

        with open(self.meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("run_signature") != self.signature:
            raise RuntimeError("Checkpoint config does not match this run.")

        with open(self.results_path, "r+b") as f:
            f.truncate(int(meta["committed_offset"]))

        records: Dict[str, dict] = {}
        with open(self.results_path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("_run_signature") != self.signature:
                    raise RuntimeError(f"Run signature mismatch at line {line_no}.")
                records[row["question_id"]] = row

        state_path = os.path.join(self.out_dir, meta["state_file"])
        if not os.path.exists(state_path):
            raise RuntimeError(f"Missing FC/RNG checkpoint: {state_path}")

        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if self.feature_clipper is not None:
            self.feature_clipper.load_state_dict(payload["feature_clipper"])
        restore_rng_state(payload["rng_state"])

        return ResumeState(
            records_by_id=records,
            committed_offset=int(meta["committed_offset"]),
            old_state_file=meta["state_file"],
            last_question_id=meta.get("last_question_id"),
        )

    def save(
        self,
        result_file,
        completed_count: int,
        last_question_id: Optional[str],
        old_state_file: Optional[str],
    ) -> str:
        result_file.flush()
        os.fsync(result_file.fileno())
        committed_offset = result_file.tell()

        state_payload = {
            "feature_clipper": (
                self.feature_clipper.state_dict() if self.feature_clipper else None
            ),
            "rng_state": capture_rng_state(),
        }
        state_basename = f"{self.run_name}_state_{completed_count:05d}.pt"
        state_path = os.path.join(self.out_dir, state_basename)
        state_tmp = state_path + ".tmp"
        with open(state_tmp, "wb") as f:
            torch.save(state_payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(state_tmp, state_path)

        atomic_write_json(
            self.meta_path,
            {
                "run_signature": self.signature,
                "committed_offset": int(committed_offset),
                "completed_count": int(completed_count),
                "last_question_id": last_question_id,
                "state_file": state_basename,
                "updated_at_unix": time.time(),
            },
        )

        if old_state_file and old_state_file != state_basename:
            old_path = os.path.join(self.out_dir, old_state_file)
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError:
                    pass

        return state_basename

    def write_config(self, config: dict) -> None:
        atomic_write_json(self.config_path, config)

    # ------------------------------------------------------------------

    def _reset_rng_and_fc(self) -> None:
        if self.feature_clipper is not None:
            self.feature_clipper.reset()
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
