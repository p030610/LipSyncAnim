from __future__ import annotations

from dataclasses import dataclass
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
    teacher_embed_path: str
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
    teacher_embed_dim: int
    temporal_layers: int
    graph_layers: int
    dropout: float
    predict_delta_from_mean: bool
    use_teeth_control: bool = True


@dataclass
class LossConfig:
    coord: float
    inner_coord: float
    outer_coord: float
    teacher: float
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
class Config:
    project: ProjectConfig
    data: DataConfig
    model: ModelConfig
    loss: LossConfig
    train: TrainConfig


def _construct(dataclass_type: type[Any], payload: dict[str, Any]) -> Any:
    return dataclass_type(**payload)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(
        project=_construct(ProjectConfig, raw["project"]),
        data=_construct(DataConfig, raw["data"]),
        model=_construct(ModelConfig, raw["model"]),
        loss=_construct(LossConfig, raw["loss"]),
        train=_construct(TrainConfig, raw["train"]),
    )
