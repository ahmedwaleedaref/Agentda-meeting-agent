"""Run configs, prediction-run folders, scoring folders and results.csv.

Folder layout:
    runs/<pred_run_id>/                    pred_run_id = YYYY-MM-DD_HHMM_<config name>_<model name>
        config.yaml                        exact copy of the config file used
        meta.json                          run manifest (see ``start_meta`` / ``finish_meta``)
        predictions/<meeting_id>.json      MeetingAnn                    (scripts/predict.py)
        pred_info/<meeting_id>.json        failures, invalid IDs, usage
        scores/<score_id>/                 score_id = sNN_<judge prompt version>_<matching>
            score_meta.json                judge model, prompt + hash, matching, git, timestamp
            matches/<meeting_id>.json      final pairs, per-pair evidence scores (scripts/score.py)
            metrics.json
    results/results.csv                    one row per scoring (committed to git)

A run folder or scoring folder is never overwritten and never edited by hand.
"""

import csv
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from agentda.eval.judge import JudgeConfig
from agentda.ledger.config import LedgerConfig
from agentda.llm.client import LLMConfig

# --- configs --------------------------------------------------------------------------------------


class DatasetConfig(BaseModel):
    """Which meetings to load."""

    name: str  # "ami"
    root: str  # data/AMI
    split_file: str  # splits/ami.json
    split: str  # "test"
    data_version: str  # "v1"


class PipelineConfig(BaseModel):
    """Which pipeline to run, with which prompt."""

    name: str  # "standard"
    prompt: str  # prompts/standard/v001.md
    speaker_info: bool = False  # transcript shows speaker name (if any) and role: "[B, Project Manager]"
    show_time: bool = False  # transcript shows each utterance's start time: "[02:13]"
    ledger: LedgerConfig | None = None  # settings of the "p2_ledger" pipeline


class RunConfig(BaseModel):
    """A prediction run: one complete YAML file (configs/base/ or tasks/<task>/experiments/<exp>/)."""

    name: str
    dataset: DatasetConfig
    pipeline: PipelineConfig
    llm: LLMConfig


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping at the top level."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return data


def load_run_config(path: str | Path) -> RunConfig:
    """Load and validate a run config YAML (a complete config; there is no inheritance)."""
    return RunConfig.model_validate(load_yaml(path))


def load_judge_config(path: str | Path) -> JudgeConfig:
    """Load and validate a judge config YAML."""
    return JudgeConfig.model_validate(load_yaml(path))


def task_and_experiment(config_path: str | Path) -> tuple[str, str]:
    """Task and experiment names from a path ``.../tasks/<task>/experiments/<exp>/<file>``.

    Returns ``("", "")`` when the config is not inside ``tasks/``.
    """
    parts = Path(config_path).parts
    for i, part in enumerate(parts):
        is_experiment_path = part == "tasks" and len(parts) == i + 5 and parts[i + 2] == "experiments"
        if is_experiment_path:
            task = parts[i + 1]
            experiment = parts[i + 3]
            return task, experiment
    return "", ""


def config_name(config_path: str | Path, cfg: RunConfig) -> str:
    """Name used in the run ID: the experiment folder name if the config is under ``tasks/``, else ``cfg.name``."""
    _task, experiment = task_and_experiment(config_path)
    if experiment:
        return experiment
    return cfg.name


# --- small helpers --------------------------------------------------------------------------------


def now_iso(now: datetime | None = None) -> str:
    """Timestamp as ``YYYY-MM-DDTHH:MM:SS`` (local time)."""
    if now is None:
        now = datetime.now()
    return now.isoformat(timespec="seconds")


def file_hash(path: str | Path) -> str:
    """SHA-256 of a file's bytes (used for prompt files)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_hashes(pipeline: PipelineConfig) -> dict[str, str]:
    """Hash of every prompt file the pipeline uses, by path."""
    paths = [pipeline.prompt]
    if pipeline.ledger is not None:
        paths.extend(pipeline.ledger.prompt_files())
    hashes: dict[str, str] = {}
    for path in paths:
        hashes[path] = file_hash(path)
    return hashes


def prompt_version(prompt_path: str | Path) -> str:
    """Prompt version = file name without extension: ``prompts/judge/v001.md`` -> ``v001``."""
    return Path(prompt_path).stem


def write_json(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as indented UTF-8 JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def read_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


# --- git ------------------------------------------------------------------------------------------


def git_info(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Current git commit and whether the working tree is dirty: ``{"commit", "dirty"}``.

    Untracked files count as dirty (ignored files such as data/ and runs/ do not).
    Outside a git repo: ``{"commit": None, "dirty": True}``.
    """
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=False)
    if head.returncode != 0:
        return {"commit": None, "dirty": True}
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True, check=False)
    dirty = status.stdout.strip() != ""
    return {"commit": head.stdout.strip(), "dirty": dirty}


def check_clean_tree(git: dict[str, Any], allow_dirty: bool) -> None:
    """Raise if the git tree is dirty, unless ``allow_dirty`` is set."""
    if git["dirty"] and not allow_dirty:
        raise RuntimeError(
            "git working tree is dirty (uncommitted or untracked files). "
            "Commit your changes first, or pass --allow-dirty (recorded in meta.json)."
        )


# --- prediction runs ------------------------------------------------------------------------------


def make_pred_run_id(name: str, model: str, now: datetime) -> str:
    """``YYYY-MM-DD_HHMM_<name>_<model name>``, e.g. ``2026-12-13_1530_exp01_zero_shot_ami_test_Qwen2.5-7B-Instruct``."""
    model_name = model.split("/")[-1]  # "Qwen/Qwen2.5-7B-Instruct" -> "Qwen2.5-7B-Instruct" (no "/" in folder names)
    return f"{now:%Y-%m-%d_%H%M}_{name}_{model_name}"


def create_run_dir(runs_root: str | Path, run_id: str, config_path: str | Path) -> Path:
    """Create ``<runs_root>/<run_id>/`` with ``predictions/``, ``pred_info/`` and a byte-exact copy
    of the config as ``config.yaml``. Raises ``FileExistsError`` if the folder already exists."""
    run_dir = Path(runs_root) / run_id
    if run_dir.exists():
        raise FileExistsError(f"run folder already exists, not overwriting: {run_dir}")
    run_dir.mkdir(parents=True)
    (run_dir / "predictions").mkdir()
    (run_dir / "pred_info").mkdir()
    shutil.copyfile(config_path, run_dir / "config.yaml")
    return run_dir


def start_meta(
    cfg: RunConfig,
    run_id: str,
    config_path: str | Path,
    git: dict[str, Any],
    allow_dirty: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run manifest written when a prediction run starts (``status = "running"``)."""
    task, experiment = task_and_experiment(config_path)
    return {
        "pred_run_id": run_id,
        "status": "running",
        "config_path": str(config_path),
        "task": task,
        "experiment": experiment,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "allow_dirty": allow_dirty,
        "model": cfg.llm.model,
        "base_url": cfg.llm.base_url,
        "hardware": cfg.llm.hardware,
        "pipeline": cfg.pipeline.name,
        "prompt_path": cfg.pipeline.prompt,
        "prompt_version": prompt_version(cfg.pipeline.prompt),
        "prompt_hash": file_hash(cfg.pipeline.prompt),
        "prompt_hashes": prompt_hashes(cfg.pipeline),
        "dataset": cfg.dataset.name,
        "split": cfg.dataset.split,
        "data_version": cfg.dataset.data_version,
        "started_at": now_iso(now),
    }


def finish_meta(
    meta: dict[str, Any], pred_infos: dict[str, dict[str, Any]], n_expected: int, now: datetime | None = None
) -> dict[str, Any]:
    """Add totals over all meetings' ``pred_info`` to the manifest and mark it finished.

    ``status`` is ``"finished"`` only if every expected meeting has a prediction.
    """
    n_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    latency_s = 0.0
    cache_hits = 0
    n_invalid_ids = 0
    failures: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    for meeting_id in sorted(pred_infos):
        info = pred_infos[meeting_id]
        n_invalid_ids += info["n_invalid_ids"]
        for error in info["failures"]:
            failures.append({"meeting_id": meeting_id, "error": error})
        for name, count in info.get("counts", {}).items():  # optional, pipeline-specific
            counts[name] = counts.get(name, 0) + count
        for usage in info["usage"]:
            n_calls += 1
            prompt_tokens += usage["prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
            latency_s += usage["latency_s"]
            if usage["cache_hit"]:
                cache_hits += 1

    finished = dict(meta)
    if len(pred_infos) == n_expected:
        finished["status"] = "finished"
    else:
        finished["status"] = "incomplete"
    finished["finished_at"] = now_iso(now)
    finished["n_meetings"] = len(pred_infos)
    finished["n_llm_calls"] = n_calls
    finished["prompt_tokens"] = prompt_tokens
    finished["completion_tokens"] = completion_tokens
    finished["latency_s"] = round(latency_s, 3)
    finished["cache_hits"] = cache_hits
    finished["n_invalid_ids"] = n_invalid_ids
    finished["n_failures"] = len(failures)
    finished["failures"] = failures
    if counts:
        finished["counts"] = counts
    return finished


# --- scoring --------------------------------------------------------------------------------------


def next_score_id(run_dir: str | Path, judge_prompt_version: str, matching: str) -> str:
    """Next free ``sNN_<judge prompt version>_<matching>`` in ``<run_dir>/scores/`` (NN = highest + 1)."""
    highest = 0
    scores_dir = Path(run_dir) / "scores"
    if scores_dir.exists():
        for folder in scores_dir.iterdir():
            number_part = folder.name[1:3]  # "s07_v001_greedy" -> "07"
            if folder.is_dir() and folder.name.startswith("s") and number_part.isdigit():
                highest = max(highest, int(number_part))
    return f"s{highest + 1:02d}_{judge_prompt_version}_{matching}"


def create_score_dir(run_dir: str | Path, score_id: str) -> Path:
    """Create ``<run_dir>/scores/<score_id>/matches/``. Raises ``FileExistsError`` if it already exists."""
    score_dir = Path(run_dir) / "scores" / score_id
    if score_dir.exists():
        raise FileExistsError(f"scoring folder already exists, not overwriting: {score_dir}")
    (score_dir / "matches").mkdir(parents=True)
    return score_dir


def build_score_meta(
    judge_cfg: JudgeConfig,
    judge_config_path: str | Path,
    pred_run_id: str,
    score_id: str,
    git: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Manifest of one scoring: judge model, base_url, prompt path + hash, matching, git, timestamp."""
    return {
        "pred_run_id": pred_run_id,
        "score_id": score_id,
        "judge_config_path": str(judge_config_path),
        "judge_model": judge_cfg.llm.model,
        "judge_base_url": judge_cfg.llm.base_url,
        "judge_prompt_path": judge_cfg.prompt,
        "judge_prompt_version": prompt_version(judge_cfg.prompt),
        "judge_prompt_hash": file_hash(judge_cfg.prompt),
        "matching": judge_cfg.matching,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "scored_at": now_iso(now),
    }


# --- results.csv ----------------------------------------------------------------------------------

RESULTS_COLUMNS: list[str] = [
    "pred_run_id",
    "score_id",
    "task",
    "experiment",
    "model",
    "extraction_prompt_version",
    "judge_model",
    "judge_prompt_version",
    "matching",
    "split",
    "action_items_p",
    "action_items_r",
    "action_items_f1",
    "decisions_p",
    "decisions_r",
    "decisions_f1",
    "problems_p",
    "problems_r",
    "problems_f1",
    "overall_p",
    "overall_r",
    "overall_f1",
    "evidence_micro_f1",
    "evidence_macro_f1",
    "invalid_ids",
    "date",
]


def results_row(meta: dict[str, Any], score_meta: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """One results.csv row from a run's meta.json, a scoring's score_meta.json and metrics.json."""
    row: dict[str, Any] = {
        "pred_run_id": meta["pred_run_id"],
        "score_id": score_meta["score_id"],
        "task": meta["task"],
        "experiment": meta["experiment"],
        "model": meta["model"],
        "extraction_prompt_version": meta["prompt_version"],
        "judge_model": score_meta["judge_model"],
        "judge_prompt_version": score_meta["judge_prompt_version"],
        "matching": score_meta["matching"],
        "split": meta["split"],
    }
    for group in ("action_items", "decisions", "problems", "overall"):
        for measure in ("p", "r", "f1"):
            row[f"{group}_{measure}"] = round(metrics[group][measure], 4)
    row["evidence_micro_f1"] = round(metrics["evidence_micro"]["f1"], 4)
    row["evidence_macro_f1"] = round(metrics["evidence_macro"]["f1"], 4)
    row["invalid_ids"] = metrics["n_invalid_ids"]
    row["date"] = score_meta["scored_at"][:10]  # "2026-12-13T15:30:00" -> "2026-12-13"
    return row


def append_results_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Append one row to results.csv; create the file with a header if it does not exist.

    Raises ``ValueError`` if an existing file has a different header or the row has other keys.
    """
    csv_path = Path(csv_path)
    if sorted(row) != sorted(RESULTS_COLUMNS):
        raise ValueError(f"results row keys do not match RESULTS_COLUMNS: {sorted(row)}")

    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), [])
        if header != RESULTS_COLUMNS:
            raise ValueError(f"{csv_path}: header does not match RESULTS_COLUMNS; not appending")
        write_header = False
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = True

    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
