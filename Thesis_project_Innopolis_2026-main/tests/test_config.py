from pathlib import Path

import pytest

from src.config import FeatureClippingSettings, load_config


def test_default_and_experiment_configs_are_in_sync():
    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(
        str(repo_root / "configs/experiments/coqa_opt67b_batched.yaml")
    )

    assert config.model.model_id == "facebook/opt-6.7b"
    assert config.model.revision is None
    assert config.model.max_memory is None
    assert config.model.offload_folder == "./offload"
    assert config.feature_clipping.bounds_refresh_interval == 16
    assert config.feature_clipping.target_layer == "model.decoder.layers[-2]"


def test_feature_clipping_rejects_invalid_refresh_interval():
    with pytest.raises(ValueError, match="bounds_refresh_interval"):
        FeatureClippingSettings(bounds_refresh_interval=0)
