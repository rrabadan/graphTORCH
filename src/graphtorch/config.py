"""Typed configuration dataclasses for graphTORCH.

All configurations serialize cleanly to/from JSON and plain Python dicts so
every saved model checkpoint is fully self-describing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GeometryConfig:
    """TORCH detector geometry and optical constants (aligned with TorchPID.jl)."""

    radiator_width_mm: float = 660.0
    radiator_height_mm: float = 2500.0
    radiator_depth_mm: float = 10.0
    wedge_theta_rad: float = 0.62831853
    detector_active_y_mm: float = 53.0
    param_slope: tuple[float, ...] = (
        1.31035e0,
        2.11668e-2,
        2.26502e-4,
        2.88041e-6,
        2.52544e-8,
    )
    param_ypath: tuple[float, ...] = (
        2.11098e2,
        1.36248e0,
        -4.77368e-3,
        -8.17431e-5,
        -3.15632e-6,
    )
    c_light_mm_per_ns: float = 299.792458
    mass_hypotheses_gev: tuple[float, ...] = (0.13957018, 0.493677, 0.938272088)
    pid_hypotheses: tuple[int, ...] = (211, 321, 2212)

    @property
    def radiator_half_width_mm(self) -> float:
        return 0.5 * self.radiator_width_mm

    @property
    def radiator_half_height_mm(self) -> float:
        return 0.5 * self.radiator_height_mm

    @property
    def detector_half_y_mm(self) -> float:
        return 0.5 * self.detector_active_y_mm

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeometryConfig:
        parsed = dict(data)
        for key in ("param_slope", "param_ypath", "mass_hypotheses_gev"):
            if key in parsed and isinstance(parsed[key], list):
                parsed[key] = tuple(float(v) for v in parsed[key])
        if "pid_hypotheses" in parsed and isinstance(parsed["pid_hypotheses"], list):
            parsed["pid_hypotheses"] = tuple(int(v) for v in parsed["pid_hypotheses"])
        return cls(**parsed)


@dataclass(frozen=True)
class FeatureConfig:
    """Normalization and physics feature extraction hyperparameters."""

    t0_clip_ns: float = 5.0
    t0_scale_ns: float = 1.0
    pathlength_ref_mm: float = 9600.0
    pathlength_scale_mm: float = 500.0
    hit_t_ref_ns: float = 50.0
    hit_t_scale_ns: float = 15.0
    dt_fourier_scales_ns: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    use_multi_hyp_dt: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureConfig:
        parsed = dict(data)
        if "dt_fourier_scales_ns" in parsed and isinstance(
            parsed["dt_fourier_scales_ns"], list
        ):
            parsed["dt_fourier_scales_ns"] = tuple(
                float(v) for v in parsed["dt_fourier_scales_ns"]
            )
        return cls(**parsed)


@dataclass(frozen=True)
class ModelConfig:
    """Neural architecture hyperparameters."""

    architecture: str = "attention_gnn"
    hidden_dim: int = 64
    num_layers: int = 3
    num_heads: int = 4
    hit_knn_k: int = 12
    dropout: float = 0.05
    predict_pid: bool = False

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {self.hidden_dim}")
        if self.num_heads <= 0 or self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_layers < 0:
            raise ValueError(f"num_layers must be >= 0, got {self.num_layers}")
        if self.hit_knn_k < 0:
            raise ValueError(f"hit_knn_k must be >= 0, got {self.hit_knn_k}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


@dataclass(frozen=True)
class TrainConfig:
    """Training, optimization, and data-split hyperparameters."""

    seed: int = 42
    val_fraction: float = 0.2
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    grad_clip_norm: float = 1.0
    amp: bool = True
    num_workers: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        return cls(**data)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration bundle persisted with every training run."""

    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        return cls(
            geometry=GeometryConfig.from_dict(data.get("geometry", {})),
            features=FeatureConfig.from_dict(data.get("features", {})),
            model=ModelConfig.from_dict(data.get("model", {})),
            train=TrainConfig.from_dict(data.get("train", {})),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> ExperimentConfig:
        return cls.from_dict(json.loads(payload))

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json() + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
