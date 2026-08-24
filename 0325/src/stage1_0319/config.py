from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProjectConfig:
    name: str
    output_dir: str


@dataclass
class DataConfig:
    audio_root: str
    landmark_root: str
    split_path: str
    feature_dim: int
    geometry_dim: int
    num_points: int
    context_frames: int
    sequence_length: int
    sequence_stride: int
    video_to_audio_scale: float


@dataclass
class ModelConfig:
    hidden_dim: int
    latent_dim: int
    node_dim: int
    temporal_layers: int
    graph_layers: int
    dropout: float
    predict_delta_from_mean: bool
    use_teeth_control: bool = True
    predict_teeth: bool = False
    audio_fusion: str = "mean"
    audio_fusion_hidden_dim: int = 0


@dataclass
class LossConfig:
    coord: float
    inner_coord: float
    outer_coord: float
    teeth: float
    inner_teeth: float
    outer_teeth: float
    ratio: float
    center: float
    closure: float
    containment: float
    edge: float
    laplacian: float
    symmetry: float
    aperture: float
    velocity: float
    accel: float


@dataclass
class TrainConfig:
    seed: int
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4


@dataclass
class AblationConfig:
    name: str = "A0_baseline_ctx5"
    audio_mode: str = "fixed"
    index_audio_context: int = 0
    multi_window_contexts: list[int] = field(default_factory=lambda: [1, 2, 4])
    speed_sensitivity: float = 0.5
    speed_min_scale: float = 0.5
    speed_max_scale: float = 1.75
    speed_scale_mode: str = "inverse"
    speed_smoothing_radius: int = 2
    label_path: str = ""
    rounded_classes: list[int] = field(default_factory=lambda: [18, 9, 17, 23])
    rounded_source: str = "label_or_geometry"
    rounded_geometry_width_ratio_threshold: float = 0.55
    rounded_geometry_aperture_min: float = 0.0
    rounded_tail_weight: float = 0.0
    rounded_inner_width_weight: float = 1.0
    rounded_roundness_weight: float = 1.0
    rounded_width_ratio_weight: float = 1.0
    rounded_aperture_weight: float = 0.0
    triplet_weight: float = 0.0
    triplet_margin: float = 0.2


@dataclass
class Config:
    project: ProjectConfig
    data: DataConfig
    model: ModelConfig
    loss: LossConfig
    train: TrainConfig
    ablation: AblationConfig = field(default_factory=AblationConfig)


def _construct(dataclass_type: type[Any], payload: dict[str, Any]) -> Any:
    return dataclass_type(**payload)


def _expand_string_values(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {key: _expand_string_values(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_expand_string_values(value) for value in payload]
    if isinstance(payload, str):
        return os.path.expanduser(os.path.expandvars(payload))
    return payload


def load_config(path: str | Path) -> Config:
    raw = _expand_string_values(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return Config(
        project=_construct(ProjectConfig, raw["project"]),
        data=_construct(DataConfig, raw["data"]),
        model=_construct(ModelConfig, raw["model"]),
        loss=_construct(LossConfig, raw["loss"]),
        train=_construct(TrainConfig, raw["train"]),
        ablation=_construct(AblationConfig, raw.get("ablation", {})),
    )
