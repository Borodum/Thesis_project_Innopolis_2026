import json
import os

import torch

from src.checkpointing import CheckpointManager


def _write_fake_records(path, records):
    with open(path, "wb") as f:
        for r in records:
            f.write((json.dumps(r) + "\n").encode("utf-8"))


def test_checkpoint_roundtrip(tmp_path):
    run_dir = str(tmp_path)
    cm = CheckpointManager(run_dir, "test_run", "sig123", feature_clipper=None)
    state = cm.load_or_init()
    assert state.records_by_id == {}

    _write_fake_records(cm.results_path, [
        {"question_id": "0_0", "_run_signature": "sig123", "score": 1.0},
        {"question_id": "0_1", "_run_signature": "sig123", "score": 2.0},
    ])
    with open(cm.results_path, "ab") as f:
        f.flush()
        os.fsync(f.fileno())
        cm.save(f, completed_count=2, last_question_id="0_1", old_state_file=None)

    cm2 = CheckpointManager(run_dir, "test_run", "sig123", feature_clipper=None)
    state2 = cm2.load_or_init()
    assert set(state2.records_by_id.keys()) == {"0_0", "0_1"}
    assert state2.last_question_id == "0_1"


def test_uncommitted_tail_truncated(tmp_path):
    run_dir = str(tmp_path)
    cm = CheckpointManager(run_dir, "test_run", "sigXYZ", feature_clipper=None)
    cm.load_or_init()

    _write_fake_records(cm.results_path, [
        {"question_id": "0_0", "_run_signature": "sigXYZ", "score": 1.0},
    ])
    with open(cm.results_path, "ab") as f:
        f.flush()
        cm.save(f, 1, "0_0", None)

    # Simulate a crash: append an extra row after the last commit.
    with open(cm.results_path, "ab") as f:
        f.write((json.dumps(
            {"question_id": "0_1", "_run_signature": "sigXYZ", "score": 2.0}
        ) + "\n").encode())

    cm3 = CheckpointManager(run_dir, "test_run", "sigXYZ", feature_clipper=None)
    state3 = cm3.load_or_init()
    assert set(state3.records_by_id.keys()) == {"0_0"}


def test_signature_mismatch_raises(tmp_path):
    run_dir = str(tmp_path)
    cm = CheckpointManager(run_dir, "test_run", "sigA", feature_clipper=None)
    cm.load_or_init()
    with open(cm.results_path, "ab") as f:
        f.write((json.dumps({"question_id": "0_0", "_run_signature": "sigA"}) + "\n").encode())
        f.flush()
        cm.save(f, 1, "0_0", None)

    with pytest_raises(RuntimeError):
        CheckpointManager(run_dir, "test_run", "sigB", feature_clipper=None).load_or_init()


def pytest_raises(exc_type):
    import pytest
    return pytest.raises(exc_type)


def test_checkpoint_restores_feature_clipper_state(tmp_path):
    import torch
    import torch.nn as nn

    from src.models.feature_clipping import FeatureClippingMemoryBank

    fc = FeatureClippingMemoryBank(
        module=nn.Identity(), hidden_size=2, capacity=2, percentile=10.0,
        bounds_refresh_interval=3,
    )
    cm = CheckpointManager(
        str(tmp_path), "fc_resume", "sig-fc", feature_clipper=fc
    )
    cm.load_or_init()
    fc._push(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16))
    fc.forwards_since_refresh = 2
    with open(cm.results_path, "ab") as result_file:
        cm.save(result_file, completed_count=0, last_question_id=None,
                old_state_file=None)

    fc_restored = FeatureClippingMemoryBank(
        module=nn.Identity(), hidden_size=2, capacity=2, percentile=10.0,
        bounds_refresh_interval=3,
    )
    cm_restored = CheckpointManager(
        str(tmp_path), "fc_resume", "sig-fc", feature_clipper=fc_restored
    )
    cm_restored.load_or_init()

    assert torch.equal(fc_restored.buffer, fc.buffer)
    assert fc_restored.size == 2
    assert fc_restored.forwards_since_refresh == 2
    assert fc_restored.bounds_refresh_interval == 3

    fc.remove()
    fc_restored.remove()
