"""The selector config (``configs/base/selector_a.yaml``), validated with Pydantic.

Unknown keys are errors, so a typo in a config fails at load time instead of being ignored.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    """Base class: reject unknown keys."""

    model_config = ConfigDict(extra="forbid")


class DatasetConfig(Strict):
    root: str
    split_file: str
    train_split: str
    val_split: str
    data_version: str


class WindowConfig(Strict):
    k: int = Field(ge=0)
    strip_markers: bool
    max_tokens: int = Field(gt=0)


class ModelConfig(Strict):
    encoder: str
    grad_checkpointing: bool


class TrainConfig(Strict):
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    chunk_batches: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    max_grad_norm: float = Field(gt=0)
    fp16: bool
    loss: Literal["bce", "focal"]
    focal_gamma: float = Field(ge=0)
    pos_weight: float | None = Field(default=None, gt=0)
    log_every: int = Field(ge=1)
    seed: int


class ScoreConfig(Strict):
    target_recall: float = Field(gt=0, le=1)
    budgets: list[float]


class SelectorConfig(Strict):
    name: str
    dataset: DatasetConfig
    window: WindowConfig
    model: ModelConfig
    train: TrainConfig
    score: ScoreConfig
    hardware: str | None = None


def load_config(path: str | Path) -> SelectorConfig:
    """Read and validate a selector config YAML."""
    with Path(path).open(encoding="utf-8") as f:
        return SelectorConfig.model_validate(yaml.safe_load(f))
