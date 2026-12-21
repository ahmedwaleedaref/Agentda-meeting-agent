"""Selector run config: one complete YAML file (configs/base/selector_b.yaml or an experiment's copy)."""

from pathlib import Path

from pydantic import BaseModel

from agentda.runs import load_yaml


class SelectorDatasetConfig(BaseModel):
    """Which meetings to train and validate on."""

    name: str  # "ami"
    root: str  # data/AMI
    split_file: str  # splits/ami.json
    train_split: str  # "train"
    val_split: str  # "dev": best epoch and threshold are chosen here
    data_version: str  # "v1"


class SelectorModelConfig(BaseModel):
    """Design B: utterance encoder -> speaker / position features -> sequence Transformer -> one logit per utterance."""

    encoder: str  # Hugging Face model ID, e.g. microsoft/deberta-v3-base
    pool: str  # "mean" (over real tokens) or "cls"
    max_tokens: int  # tokens per utterance, including special tokens; longer utterances are cut
    strip_markers: bool  # drop AMI markers such as <disfmarker>, <vocalsound> before tokenizing
    sequence_layers: int  # 0 = no sequence layer (the ablation): each utterance is scored from its own vector
    heads: int
    ff_dim: int
    dropout: float
    max_speakers: int  # size of the speaker-index embedding (AMI meetings have 4 speakers)
    freeze_encoder: bool  # true: utterance vectors are computed once with no gradient; only the layers above train
    grad_checkpointing: bool  # encoder only; saves memory when the encoder is fine-tuned


class SelectorTrainConfig(BaseModel):
    """Training loop."""

    chunk_size: int  # utterances per chunk; 0 = the whole meeting is one chunk
    epochs: int
    encoder_lr: float
    new_lr: float  # LR of the layers trained from scratch (speaker / same-speaker embeddings, sequence layer, head)
    weight_decay: float
    warmup_ratio: float
    max_grad_norm: float
    grad_accum_steps: int  # chunks per optimizer step
    fp16: bool  # mixed precision (GPU only; ignored on the CPU)
    loss: str  # "bce" (weighted binary cross-entropy) or "focal"
    focal_gamma: float  # used when loss = "focal"
    pos_weight: float | None  # weight of a positive in the loss; null = negatives / positives in the train split
    encode_batch: int  # utterances per encoder call when no gradient is needed (frozen encoder, inference)
    log_every: int  # optimizer steps between log lines
    seed: int


class SelectorScoreConfig(BaseModel):
    """How a run is scored."""

    target_recall: float  # the threshold is the highest one that reaches this recall on the val split
    budgets: list[float]  # also report recall at these fractions of each meeting, picked by score


class SelectorRunConfig(BaseModel):
    """A selector training run."""

    name: str
    dataset: SelectorDatasetConfig
    model: SelectorModelConfig
    train: SelectorTrainConfig
    score: SelectorScoreConfig
    hardware: str | None = None  # free text, e.g. "Kaggle 2x T4" (recorded in meta.json)


def load_selector_config(path: str | Path) -> SelectorRunConfig:
    """Load and validate a selector config YAML (a complete config; there is no inheritance)."""
    cfg = SelectorRunConfig.model_validate(load_yaml(path))
    if cfg.model.pool not in ("mean", "cls"):
        raise ValueError(f"model.pool must be 'mean' or 'cls', got {cfg.model.pool!r}")
    if cfg.train.loss not in ("bce", "focal"):
        raise ValueError(f"train.loss must be 'bce' or 'focal', got {cfg.train.loss!r}")
    return cfg
