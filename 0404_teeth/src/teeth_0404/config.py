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
    label_root: str
    feature_dim: int
    context_frames: int
    video_to_audio_scale: float


@dataclass
class ModelConfig:
    hidden_dim: int
    latent_dim: int
    dropout: float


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
    train: TrainConfig


def _construct(dataclass_type: type[Any], payload: dict[str, Any]) -> Any:
    return dataclass_type(**payload)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(
        project=_construct(ProjectConfig, raw["project"]),
        data=_construct(DataConfig, raw["data"]),
        model=_construct(ModelConfig, raw["model"]),
        train=_construct(TrainConfig, raw["train"]),
    )
