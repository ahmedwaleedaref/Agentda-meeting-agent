"""Selector run folders: ``runs/selector_a/<run_id>/``.

    config.yaml      byte-exact copy of the config used
    meta.json        what ran (git commit, seed, data version, hardware) and the outcome (best epoch, dev AP)
    history.jsonl    one line per log step and per epoch
    model/           weights (fp16) + tokenizer of the best epoch
    scores/<split>.json   {utt_id: score}; written once, never overwritten

run_id = ``YYYY-MM-DD_HHMM_<experiment or config name>_seed<seed>``.
"""

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from agentda.runs import now_iso, task_and_experiment
from agentda.selector_a.config import SelectorConfig


def make_run_id(config_path: str | Path, cfg: SelectorConfig, seed: int, now: datetime) -> str:
    """Run ID from the time, the experiment folder name (or ``cfg.name`` outside ``tasks/``) and the seed."""
    _task, experiment = task_and_experiment(config_path)
    name = experiment if experiment else cfg.name
    return f"{now.strftime('%Y-%m-%d_%H%M')}_{name}_seed{seed}"


def create_run_dir(runs_root: str | Path, run_id: str, config_path: str | Path) -> Path:
    """Create the run folder with a copy of the config. Raises ``FileExistsError`` if it exists."""
    run_dir = Path(runs_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, run_dir / "config.yaml")
    return run_dir


def start_meta(
    cfg: SelectorConfig, run_id: str, config_path: str | Path, seed: int, git: dict[str, Any], allow_dirty: bool
) -> dict[str, Any]:
    """The run manifest at start (``status = "running"``)."""
    task, experiment = task_and_experiment(config_path)
    return {
        "run_id": run_id,
        "task": task,
        "experiment": experiment,
        "config_path": str(config_path),
        "encoder": cfg.model.encoder,
        "k": cfg.window.k,
        "seed": seed,
        "data_version": cfg.dataset.data_version,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "allow_dirty": allow_dirty,
        "hardware": cfg.hardware,
        "started": now_iso(),
        "status": "running",
    }
