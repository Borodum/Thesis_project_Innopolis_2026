import numpy as np

from src.evaluation.metrics import evaluate_scorer


def test_auroc_perfect_separation():
    eigens = np.array([0.1, 0.2, 0.8, 0.9])
    correct = np.array([1, 1, 0, 0])
    scores = np.array([1.0, 0.9, 0.2, 0.1])
    m = evaluate_scorer(eigens, scores, correct)
    assert m.auroc == 1.0
    assert m.n_correct == 2
    assert m.n_hallucinations == 2


def test_auroc_single_class_returns_nan():
    eigens = np.array([0.5, 0.6, 0.7])
    correct = np.array([1, 1, 1])
    scores = np.array([1.0, 1.0, 1.0])
    m = evaluate_scorer(eigens, scores, correct)
    assert np.isnan(m.auroc)


def test_pcc_perfect_negative_correlation():
    # eigens increasing, correctness decreasing -> pcc(-eigens, correct) = 1
    eigens = np.array([0.1, 0.2, 0.3, 0.4])
    correct = np.array([1.0, 0.8, 0.6, 0.4])
    m = evaluate_scorer(eigens, correct, (correct > 0.5).astype(int))
    assert abs(m.pcc - 1.0) < 1e-6
