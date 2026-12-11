import numpy as np
import pytest
import torch

from src.scoring.eigenscore import EigenScore, eigenscore_from_embeddings


def test_eigenscore_identity_embeddings():
    # If embeddings are multiples of each other, covariance is rank-1,
    # all-but-one singular values ≈ 0 + alpha regularizer.
    base = torch.randn(4096)
    x = torch.stack([base * (i + 1) for i in range(5)])
    score, s = eigenscore_from_embeddings(x, alpha=1e-3)
    assert np.isfinite(score)
    # Top singular value should dominate.
    assert s[0] > 100 * s[1]


def test_eigenscore_orthogonal_embeddings():
    x = torch.eye(16) * 10.0  # 16 orthogonal, unit-scaled samples
    score, s = eigenscore_from_embeddings(x, alpha=1e-3)
    assert np.isfinite(score)
    # All singular values should be roughly equal.
    nonzero = s[s > 1e-1]
    assert np.allclose(nonzero, nonzero[0], rtol=0.05)


def test_eigenscore_requires_min_k():
    with pytest.raises(ValueError):
        eigenscore_from_embeddings(torch.randn(2, 16), alpha=1e-3)


def test_eigenscore_deterministic():
    torch.manual_seed(0)
    x = torch.randn(10, 64)
    a, _ = eigenscore_from_embeddings(x, alpha=1e-3)
    b, _ = eigenscore_from_embeddings(x, alpha=1e-3)
    assert a == b
