import torch
import torch.nn as nn

from src.models.feature_clipping import FeatureClippingMemoryBank


def _make_fc(hidden=4, capacity=3, percentile=10.0):
    # nn.Linear is used only as a hook target; we never call it in these tests.
    return FeatureClippingMemoryBank(
        module=nn.Linear(hidden, hidden),
        hidden_size=hidden, capacity=capacity, percentile=percentile,
    )


def test_fifo_wrap_preserves_expected_rows():
    fc = _make_fc(hidden=4, capacity=3)
    for row in [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]:
        fc._push(torch.tensor([row], dtype=torch.float16))

    assert fc.size == 3
    rows = {tuple(r.tolist()) for r in fc.buffer.float()}
    expected = {(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16)}
    assert rows == expected


def test_no_bounds_before_bank_is_full():
    fc = _make_fc(hidden=4, capacity=3)
    fc._push(torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float16))
    fc._refresh_bounds()
    assert fc.lower is None and fc.upper is None


def test_bounds_computed_when_full():
    fc = _make_fc(hidden=2, capacity=2, percentile=10.0)
    fc._push(torch.tensor([[1.0, 10.0], [5.0, 20.0]], dtype=torch.float16))
    fc._refresh_bounds()
    # 10th percentile per column (linear interpolation):
    #   col 0: 1 + 0.1 * (5 - 1) = 1.4 ; 90th: 1 + 0.9 * (5 - 1) = 4.6
    #   col 1: 10 + 0.1 * (20 - 10) = 11 ; 90th: 10 + 0.9 * (20 - 10) = 19
    assert torch.allclose(fc.lower, torch.tensor([1.4, 11.0]), atol=1e-3)
    assert torch.allclose(fc.upper, torch.tensor([4.6, 19.0]), atol=1e-3)


def test_state_dict_roundtrip():
    fc = _make_fc(hidden=4, capacity=3)
    for row in [[1, 2, 3, 4], [5, 6, 7, 8]]:
        fc._push(torch.tensor([row], dtype=torch.float16))

    state = fc.state_dict()
    fc2 = _make_fc(hidden=4, capacity=3)
    fc2.load_state_dict(state)

    assert fc2.size == 2
    assert fc2.write_pos == 2
    assert torch.equal(fc2.buffer, fc.buffer)
