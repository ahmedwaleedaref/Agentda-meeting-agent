"""Selector configs: one complete YAML file (configs/base/selector_ami.yaml or an experiment's config.yaml).

The training fields are smi's SETTINGS dict (scripts/trial_run.py, C1/encoder-baseline @ 1fefa4d) as a config.
Separate from runs.RunConfig: the selector has its own runs and results.
"""

from pathlib import Path

from pydantic import BaseModel


class SelectorDataConfig(BaseModel):
    """Which meetings to train on and score."""

    root: str  # data/AMI
    split_file: str  # splits/ami.json
    train_split: str  # "train"
    val_split: str  # "dev": best epoch and threshold are chosen here
    data_version: str  # "v1"


class SelectorModelConfig(BaseModel):
    """Which design and checkpoint."""

    design: str  # "A" (windowed cross-encoder) ; "B" / "C" (hierarchical) later
    name_or_path: str  # "microsoft/deberta-v3-base"


class SelectorTrainConfig(BaseModel):
    """smi's SETTINGS, one field each."""

    past_k: int
    future_k: int
    max_length: int
    separator: str
    markers: list[str]
    speaker_tags: bool
    batch_size: int
    chunk_batches: int
    lr: float
    weight_decay: float
    epochs: int
    warmup_ratio: float
    grad_accum_steps: int
    max_grad_norm: float
    log_every: int
    fp16: bool
    fused_optimizer: bool
    grad_checkpointing: bool
    seeds: list[int]


class SelectorConfig(BaseModel):
    """A selector run."""

    name: str
    data: SelectorDataConfig
    model: SelectorModelConfig
    train: SelectorTrainConfig


def load_selector_config(path: str | Path) -> SelectorConfig:
    """Read and validate a selector YAML config (runs.load_yaml + SelectorConfig.model_validate)."""
    raise NotImplementedError
