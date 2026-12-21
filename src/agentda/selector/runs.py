"""Selector run folders, scoring folders and results/selector.csv.

Folder layout:
    runs/<run_id>/                          run_id = YYYY-MM-DD_HHMM_<config name>_seed<seed>
        config.yaml                         exact copy of the config file used
        meta.json                           run manifest (``start_meta``; best epoch etc. added at the end)
        history.jsonl                       one line per log event (train loss, val average precision per epoch)
        best.pt                             weights of the best epoch (without the encoder if it was frozen)
        predictions/<split>/<meeting_id>.jsonl    {"utt_id", "score"} per utterance, in time order
        scores/<score_id>/                  score_id = sNN_<split>
            score_meta.json                 threshold, the split it was picked on, git, timestamp
            metrics.json
    results/selector.csv                    one row per scoring (committed to git)

A run folder or scoring folder is never overwritten and never edited by hand.
"""

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from agentda.runs import now_iso, task_and_experiment
from agentda.selector.config import SelectorRunConfig


def selector_config_name(config_path: str | Path, cfg: SelectorRunConfig) -> str:
    """The experiment folder name if the config is under ``tasks/``, else ``cfg.name``."""
    _task, experiment = task_and_experiment(config_path)
    if experiment:
        return experiment
    return cfg.name


def make_selector_run_id(name: str, seed: int, now: datetime) -> str:
    """``YYYY-MM-DD_HHMM_<name>_seed<seed>``, e.g. ``2026-12-21_0930_exp01_frozen_seed42``."""
    return f"{now:%Y-%m-%d_%H%M}_{name}_seed{seed}"


def create_selector_run_dir(runs_root: str | Path, run_id: str, config_path: str | Path) -> Path:
    """Create ``<runs_root>/<run_id>/`` with ``predictions/`` and a byte-exact copy of the config.

    Raises ``FileExistsError`` if the folder already exists.
    """
    run_dir = Path(runs_root) / run_id
    if run_dir.exists():
        raise FileExistsError(f"run folder already exists, not overwriting: {run_dir}")
    run_dir.mkdir(parents=True)
    (run_dir / "predictions").mkdir()
    shutil.copyfile(config_path, run_dir / "config.yaml")
    return run_dir


def selector_start_meta(
    cfg: SelectorRunConfig,
    run_id: str,
    config_path: str | Path,
    git: dict[str, Any],
    allow_dirty: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run manifest written when a training run starts (``status = "running"``)."""
    task, experiment = task_and_experiment(config_path)
    return {
        "run_id": run_id,
        "status": "running",
        "config_path": str(config_path),
        "task": task,
        "experiment": experiment,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "allow_dirty": allow_dirty,
        "encoder": cfg.model.encoder,
        "seed": cfg.train.seed,
        "hardware": cfg.hardware,
        "dataset": cfg.dataset.name,
        "train_split": cfg.dataset.train_split,
        "val_split": cfg.dataset.val_split,
        "data_version": cfg.dataset.data_version,
        "started_at": now_iso(now),
    }


def write_predictions(path: str | Path, utt_ids: list[str], scores: list[float]) -> None:
    """Write one meeting's scores as JSONL, one ``{"utt_id", "score"}`` per utterance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for utt_id, score in zip(utt_ids, scores, strict=True):
            f.write(json.dumps({"utt_id": utt_id, "score": round(score, 6)}) + "\n")


def read_predictions(path: str | Path) -> tuple[list[str], list[float]]:
    """Read one meeting's prediction JSONL: ``(utt_ids, scores)``."""
    utt_ids: list[str] = []
    scores: list[float] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            utt_ids.append(row["utt_id"])
            scores.append(float(row["score"]))
    return utt_ids, scores


def next_selector_score_id(run_dir: str | Path, split: str) -> str:
    """Next free ``sNN_<split>`` in ``<run_dir>/scores/`` (NN = highest + 1)."""
    highest = 0
    scores_dir = Path(run_dir) / "scores"
    if scores_dir.exists():
        for folder in scores_dir.iterdir():
            number_part = folder.name[1:3]  # "s02_dev" -> "02"
            if folder.is_dir() and folder.name.startswith("s") and number_part.isdigit():
                highest = max(highest, int(number_part))
    return f"s{highest + 1:02d}_{split}"


SELECTOR_RESULTS_COLUMNS: list[str] = [
    "run_id",
    "score_id",
    "task",
    "experiment",
    "encoder",
    "seed",
    "split",
    "threshold_split",
    "target_recall",
    "threshold",
    "p",
    "r",
    "f1",
    "average_precision",
    "selected_fraction",
    "random_floor_r",
    "pair_recall",
    "r_at_budget",
    "date",
]


def _budget_text(recall_at_budget: dict[str, float]) -> str:
    """``"0.1:0.61 0.2:0.80"``: recall at each budget, in one CSV cell."""
    parts: list[str] = []
    for budget, recall in recall_at_budget.items():
        parts.append(f"{budget}:{recall:.4f}")
    return " ".join(parts)


def selector_results_row(meta: dict[str, Any], score_meta: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """One results/selector.csv row from a run's meta.json, a scoring's score_meta.json and metrics.json."""
    return {
        "run_id": meta["run_id"],
        "score_id": score_meta["score_id"],
        "task": meta["task"],
        "experiment": meta["experiment"],
        "encoder": meta["encoder"],
        "seed": meta["seed"],
        "split": score_meta["split"],
        "threshold_split": score_meta["threshold_split"],
        "target_recall": score_meta["target_recall"],
        "threshold": round(metrics["threshold"], 6),
        "p": round(metrics["p"], 4),
        "r": round(metrics["r"], 4),
        "f1": round(metrics["f1"], 4),
        "average_precision": round(metrics["average_precision"], 4),
        "selected_fraction": round(metrics["selected_fraction"], 4),
        "random_floor_r": round(metrics["random_floor_r"], 4),
        "pair_recall": round(metrics["pair_recall"], 4),
        "r_at_budget": _budget_text(metrics["recall_at_budget"]),
        "date": score_meta["scored_at"][:10],
    }


def append_selector_results_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Append one row to results/selector.csv; create the file with a header if it does not exist.

    Raises ``ValueError`` if an existing file has a different header or the row has other keys.
    """
    csv_path = Path(csv_path)
    if sorted(row) != sorted(SELECTOR_RESULTS_COLUMNS):
        raise ValueError(f"results row keys do not match SELECTOR_RESULTS_COLUMNS: {sorted(row)}")
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), [])
        if header != SELECTOR_RESULTS_COLUMNS:
            raise ValueError(f"{csv_path}: header does not match SELECTOR_RESULTS_COLUMNS; not appending")
        write_header = False
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = True
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SELECTOR_RESULTS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
