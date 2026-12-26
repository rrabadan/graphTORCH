from pathlib import Path

import pytest

from graphtorch.config import (
    ExperimentConfig,
    FeatureConfig,
    GeometryConfig,
    ModelConfig,
    TrainConfig,
)


def test_experiment_config_json_roundtrip(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        geometry=GeometryConfig(),
        features=FeatureConfig(dt_fourier_scales_ns=(0.05, 0.2, 1.0, 5.0)),
        model=ModelConfig(hidden_dim=128, num_layers=4, num_heads=8, predict_pid=True),
        train=TrainConfig(batch_size=32, epochs=10, lr=5e-4, amp=False),
    )
    path = cfg.save_json(tmp_path / "run" / "config.json")
    loaded = ExperimentConfig.load_json(path)

    assert loaded == cfg
    assert isinstance(loaded.geometry.param_slope, tuple)
    assert isinstance(loaded.geometry.pid_hypotheses, tuple)
    assert isinstance(loaded.features.dt_fourier_scales_ns, tuple)


def test_geometry_derived_properties() -> None:
    geom = GeometryConfig()
    assert geom.radiator_half_width_mm == pytest.approx(330.0)
    assert geom.radiator_half_height_mm == pytest.approx(1250.0)
    assert geom.detector_half_y_mm == pytest.approx(26.5)


def test_model_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(hidden_dim=64, num_heads=6)
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.0)
    with pytest.raises(ValueError, match="hit_knn_k"):
        ModelConfig(hit_knn_k=-1)


def test_train_config_validation() -> None:
    with pytest.raises(ValueError, match="val_fraction"):
        TrainConfig(val_fraction=0.0)
    with pytest.raises(ValueError, match="lr"):
        TrainConfig(lr=-1e-3)
