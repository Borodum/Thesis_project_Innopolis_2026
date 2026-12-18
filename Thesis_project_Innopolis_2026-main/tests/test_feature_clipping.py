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


def test_bounds_refresh_interval_and_question_boundary():
    module = nn.Identity()
    fc = FeatureClippingMemoryBank(
        module=module, hidden_size=2, capacity=1, percentile=10.0,
        bounds_refresh_interval=2,
    )
    refresh_count = 0
    original_refresh = fc._refresh_bounds

    def counted_refresh():
        nonlocal refresh_count
        refresh_count += 1
        original_refresh()

    fc._refresh_bounds = counted_refresh

    # First call fills the bank. Second call performs the initial refresh.
    module(torch.tensor([[[0.0, 0.0]]]))
    second = module(torch.tensor([[[10.0, 10.0]]]))
    assert refresh_count == 1
    assert torch.allclose(second, torch.tensor([[[0.0, 0.0]]]))

    # One intervening forward does not recompute the quantiles. The next one does.
    module(torch.tensor([[[20.0, 20.0]]]))
    fourth = module(torch.tensor([[[30.0, 30.0]]]))
    assert refresh_count == 2
    assert torch.allclose(fourth, torch.tensor([[[20.0, 20.0]]]), atol=1e-3)

    # Question boundaries force an additional refresh independent of interval.
    fc.begin_question()
    assert refresh_count == 3
    fc.remove()


def test_refresh_counter_survives_state_roundtrip():
    fc = _make_fc(hidden=2, capacity=1, percentile=10.0)
    fc.bounds_refresh_interval = 3
    fc._push(torch.tensor([[1.0, 2.0]], dtype=torch.float16))
    fc.lower = torch.tensor([0.0, 0.0])
    fc.upper = torch.tensor([3.0, 3.0])
    fc.forwards_since_refresh = 2

    state = fc.state_dict()
    fc2 = FeatureClippingMemoryBank(
        module=nn.Identity(), hidden_size=2, capacity=1, percentile=10.0,
        bounds_refresh_interval=3,
    )
    fc2.load_state_dict(state)
    assert fc2.forwards_since_refresh == 2
    assert fc2.bounds_refresh_interval == 3
    fc.remove()
    fc2.remove()


def test_opt_target_layer_path_resolves_penultimate_decoder_block():
    from src.models.feature_clipping import _resolve_module

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(4)])

    class OPTLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.decoder = Decoder()

    model = OPTLike()
    resolved = _resolve_module(model, "model.decoder.layers[-2]")
    assert resolved is model.model.decoder.layers[2]


def test_hook_preserves_tuple_output_contract():
    class TupleOutputModule(nn.Module):
        def forward(self, x):
            return x, "aux"

    module = TupleOutputModule()
    fc = FeatureClippingMemoryBank(
        module=module, hidden_size=2, capacity=1, percentile=10.0,
        bounds_refresh_interval=1,
    )
    module(torch.tensor([[[0.0, 0.0]]]))  # fill memory bank
    clipped, auxiliary = module(torch.tensor([[[10.0, 10.0]]]))

    assert auxiliary == "aux"
    assert torch.equal(clipped, torch.tensor([[[0.0, 0.0]]]))
    fc.remove()
