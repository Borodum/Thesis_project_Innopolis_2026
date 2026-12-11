"""AUROC and PCC evaluation with explicit score direction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score


@dataclass
class DetectionMetrics:
    n_questions: int
    n_correct: int
    n_hallucinations: int
    auroc: float
    pcc: float


def evaluate_scorer(
    eigenscores: np.ndarray,
    correctness_scores: np.ndarray,
    correctness_binary: np.ndarray,
) -> DetectionMetrics:
    y = np.asarray(correctness_binary).astype(int)
    y_hall = 1 - y
    eigens = np.asarray(eigenscores, dtype=float)
    correct = np.asarray(correctness_scores, dtype=float)

    if len(np.unique(y_hall)) == 2:
        auroc = float(roc_auc_score(y_hall, eigens))
    else:
        auroc = float("nan")

    if len(eigens) >= 2 and np.std(eigens) > 0 and np.std(correct) > 0:
        # Higher EigenScore = higher risk -> negate for correlation with correctness.
        pcc = float(pearsonr(-eigens, correct).statistic)
    else:
        pcc = float("nan")

    return DetectionMetrics(
        n_questions=len(eigens),
        n_correct=int(y.sum()),
        n_hallucinations=int(y_hall.sum()),
        auroc=auroc,
        pcc=pcc,
    )
