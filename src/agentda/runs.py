"""Run configs, run folders and the run manifest.

Run folder layout:
    runs/<run_id>/
        config.yaml                  copy of the run config
        meta.json                    manifest (see ``build_meta``)
        predictions/<meeting_id>.json    MeetingAnn            (written by scripts/predict.py)
        pred_info/<meeting_id>.json      failures, invalid IDs, usage
        matches/<meeting_id>.json        final pairs, per-pair evidence scores (scripts/score.py)
        metrics.json
"""

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agentda.eval.judge import JudgeConfig
from agentda.llm.client import LLMConfig


class DatasetConfig(BaseModel):
    """Which meetings to load."""

    name: str  # "ami"
    root: str  # data/AMI
    split_file: str  # splits/ami.json
    split: str  # "test"


class PipelineConfig(BaseModel):
    """Which pipeline to run, with which prompt."""

    name: str  # "standard"
    prompt: str  # prompts/standard/v001.md


class RunConfig(BaseModel):
    """A prediction run (one YAML file in configs/)."""

    name: str
    dataset: DatasetConfig
    pipeline: PipelineConfig
    llm: LLMConfig


def load_run_config(path: str | Path) -> RunConfig:
    """Load and validate a run config YAML."""
    raise NotImplementedError


def load_judge_config(path: str | Path) -> JudgeConfig:
    """Load and validate a judge config YAML."""
    raise NotImplementedError


def make_run_id(name: str, now: datetime | None = None) -> str:
    """Run ID = timestamp + short name, e.g. ``20261210-153000_standard_ami_test``."""
    raise NotImplementedError


def create_run_dir(runs_root: str | Path, run_id: str, config_path: str | Path) -> Path:
    """Create ``runs/<run_id>/`` with its subfolders and a copy of the config. Returns the folder."""
    raise NotImplementedError


def file_hash(path: str | Path) -> str:
    """SHA-256 of a file's bytes (used for the prompt file)."""
    raise NotImplementedError


def git_info() -> dict[str, Any]:
    """Current git commit and whether the working tree is dirty: ``{"commit", "dirty"}``."""
    raise NotImplementedError


def build_meta(cfg: RunConfig, run_id: str, usages: list[dict[str, Any]]) -> dict[str, Any]:
    """Run manifest: git commit, dirty flag, model, base_url, prompt path + hash, split,
    timestamp, total tokens in/out and number of cache hits (aggregated from ``usages``)."""
    raise NotImplementedError


def write_json(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as indented UTF-8 JSON, creating parent folders."""
    raise NotImplementedError
