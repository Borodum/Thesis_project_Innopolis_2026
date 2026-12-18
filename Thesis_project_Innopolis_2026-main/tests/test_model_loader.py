import sys
import types

import torch

from src.config import ModelSettings
from src.models.loader import load_model


def test_loader_pins_tokenizer_and_weights_to_resolved_commit(monkeypatch):
    calls = {}
    resolved_commit = "0123456789abcdef"

    class FakeHFConfig:
        _commit_hash = resolved_commit

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            calls["config"] = (model_id, revision)
            return FakeHFConfig()

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["tokenizer"] = (model_id, kwargs)
            return FakeTokenizer()

    class FakeModel:
        config = types.SimpleNamespace(_commit_hash=resolved_commit)

        def eval(self):
            calls["eval"] = True

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = FakeAutoConfig
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForCausalLM = FakeAutoModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    loaded = load_model(
        ModelSettings(
            revision="main",
            max_memory={"0": "20GiB", "cpu": "32GiB"},
        )
    )

    assert loaded.revision == resolved_commit
    assert calls["config"] == ("facebook/opt-6.7b", "main")
    assert calls["tokenizer"][1]["revision"] == resolved_commit
    assert calls["model"][1]["revision"] == resolved_commit
    assert calls["model"][1]["max_memory"] == {0: "20GiB", "cpu": "32GiB"}
    assert calls["model"][1]["config"]._commit_hash == resolved_commit
    assert loaded.tokenizer.pad_token == "<eos>"
    assert calls["eval"] is True
