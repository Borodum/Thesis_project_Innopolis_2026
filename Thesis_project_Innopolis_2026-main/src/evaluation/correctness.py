"""Greedy-answer correctness labels (ROUGE-L, semantic similarity)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from rouge_score import rouge_scorer


@dataclass
class CorrectnessResult:
    rougeL: List[float]
    similarity: Optional[List[float]]
    correct_rouge: List[int]
    correct_semantic: Optional[List[int]]


class CorrectnessEvaluator:
    def __init__(
        self,
        rouge_l_threshold: float = 0.5,
        semantic_threshold: float = 0.9,
        semantic_model: Optional[str] = "sentence-transformers/nli-roberta-large",
        device: str = "cpu",
    ):
        self.rouge_l_threshold = rouge_l_threshold
        self.semantic_threshold = semantic_threshold
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

        self._semantic_model = None
        if semantic_model is not None:
            from sentence_transformers import SentenceTransformer

            self._semantic_model = SentenceTransformer(semantic_model, device=device)

    def score(
        self,
        predictions: Sequence[str],
        references: Sequence[str],
        compute_semantic: bool = True,
    ) -> CorrectnessResult:
        rougeL = [
            self.rouge.score(ref, pred)["rougeL"].fmeasure
            for ref, pred in zip(references, predictions)
        ]

        similarity = None
        correct_semantic = None
        if compute_semantic and self._semantic_model is not None:
            pred_emb = self._semantic_model.encode(
                list(predictions), batch_size=64, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )
            ref_emb = self._semantic_model.encode(
                list(references), batch_size=64, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )
            similarity = np.sum(pred_emb * ref_emb, axis=1).astype(float).tolist()
            correct_semantic = [int(s > self.semantic_threshold) for s in similarity]

        return CorrectnessResult(
            rougeL=[float(x) for x in rougeL],
            similarity=similarity,
            correct_rouge=[int(x > self.rouge_l_threshold) for x in rougeL],
            correct_semantic=correct_semantic,
        )
