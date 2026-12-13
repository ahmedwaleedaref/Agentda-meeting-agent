"""Tests for run configs and run helpers in agentda.runs (no network)."""

import csv
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import pydantic
import pytest
import yaml

from agentda.runs import (
    RESULTS_COLUMNS,
    append_results_row,
    check_clean_tree,
    config_name,
    create_run_dir,
    create_score_dir,
    finish_meta,
    git_info,
    load_judge_config,
    load_run_config,
    load_yaml,
    make_pred_run_id,
    next_score_id,
    results_row,
    start_meta,
    task_and_experiment,
)

REPO = Path(__file__).parent.parent
BASE_RUN_CONFIG = REPO / "configs" / "base" / "standard_ami.yaml"
BASE_JUDGE_CONFIG = REPO / "configs" / "base" / "judge.yaml"
EXP_PATH = Path("tasks/B-standard-baseline/experiments/exp01_zero_shot_ami_test/config.yaml")


# --- configs --------------------------------------------------------------------------------------


def test_base_run_config_loads() -> None:
    cfg = load_run_config(BASE_RUN_CONFIG)
    assert cfg.name == "standard_ami"
    assert cfg.dataset.split == "test"
    assert cfg.dataset.data_version == "v1"
    assert cfg.pipeline.prompt == "prompts/standard/v001.md"
    assert cfg.llm.api_key_env == "LLM_API_KEY"
    assert cfg.llm.hardware is None


def test_base_judge_config_loads() -> None:
    cfg = load_judge_config(BASE_JUDGE_CONFIG)
    assert cfg.prompt == "prompts/judge/v001.md"
    assert cfg.matching == "greedy"
    assert cfg.llm.api_key_env == "JUDGE_API_KEY"


def test_config_missing_field_raises(tmp_path: Path) -> None:
    data = load_yaml(BASE_RUN_CONFIG)
    del data["dataset"]["data_version"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(pydantic.ValidationError, match="data_version"):
        load_run_config(path)


def test_config_not_a_mapping_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_yaml(path)


def test_config_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_yaml(tmp_path / "nope.yaml")


# --- task / experiment from the config path -------------------------------------------------------


def test_task_and_experiment_inside_tasks() -> None:
    assert task_and_experiment(EXP_PATH) == ("B-standard-baseline", "exp01_zero_shot_ami_test")


def test_task_and_experiment_absolute_path() -> None:
    assert task_and_experiment(REPO / EXP_PATH) == ("B-standard-baseline", "exp01_zero_shot_ami_test")


def test_task_and_experiment_outside_tasks() -> None:
    assert task_and_experiment("configs/base/standard_ami.yaml") == ("", "")


def test_config_name_uses_experiment_folder() -> None:
    cfg = load_run_config(BASE_RUN_CONFIG)
    assert config_name(EXP_PATH, cfg) == "exp01_zero_shot_ami_test"


def test_config_name_falls_back_to_cfg_name() -> None:
    cfg = load_run_config(BASE_RUN_CONFIG)
    assert config_name(BASE_RUN_CONFIG, cfg) == "standard_ami"


# --- prediction runs ------------------------------------------------------------------------------


def test_pred_run_id_format() -> None:
    now = datetime(2026, 12, 13, 15, 30, 59)
    run_id = make_pred_run_id("exp01_zero_shot_ami_test", "Qwen/Qwen2.5-7B-Instruct", now)
    assert run_id == "2026-12-13_1530_exp01_zero_shot_ami_test_Qwen2.5-7B-Instruct"


def test_pred_run_id_model_without_slash() -> None:
    now = datetime(2026, 1, 2, 3, 4)
    assert make_pred_run_id("standard_ami", "gpt-4o-mini", now) == "2026-01-02_0304_standard_ami_gpt-4o-mini"


def test_run_dir_holds_exact_config_copy(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "runs", "RUN1", BASE_RUN_CONFIG)
    assert (run_dir / "config.yaml").read_bytes() == BASE_RUN_CONFIG.read_bytes()
    assert (run_dir / "predictions").is_dir()
    assert (run_dir / "pred_info").is_dir()


def test_run_dir_never_overwritten(tmp_path: Path) -> None:
    create_run_dir(tmp_path / "runs", "RUN1", BASE_RUN_CONFIG)
    with pytest.raises(FileExistsError, match="not overwriting"):
        create_run_dir(tmp_path / "runs", "RUN1", BASE_RUN_CONFIG)


REQUIRED_META_KEYS = [
    "pred_run_id", "status", "config_path", "task", "experiment",
    "git_commit", "git_dirty", "allow_dirty",
    "model", "base_url", "hardware",
    "prompt_path", "prompt_version", "prompt_hash",
    "split", "data_version", "started_at", "finished_at",
    "prompt_tokens", "completion_tokens", "latency_s", "cache_hits", "n_failures", "failures",
]  # fmt: skip


def fake_usage(prompt_tokens: int, completion_tokens: int, latency_s: float, cache_hit: bool) -> dict[str, Any]:
    """One LLM call's usage, in the shape returned by llm.client.chat."""
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_s": latency_s,
        "cache_hit": cache_hit,
    }


def test_meta_has_required_keys_and_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)  # prompt paths in the config are relative to the repo root
    cfg = load_run_config(BASE_RUN_CONFIG)
    git = {"commit": "abc123", "dirty": False}
    meta = start_meta(cfg, "RUN1", EXP_PATH, git, allow_dirty=False, now=datetime(2026, 12, 13, 15, 30))
    assert meta["status"] == "running"
    assert meta["task"] == "B-standard-baseline"
    assert meta["prompt_version"] == "v001"

    pred_infos = {
        "M1": {
            "failures": [],
            "n_invalid_ids": 2,
            "usage": [fake_usage(1000, 200, 1.5, False)],
        },
        "M2": {
            "failures": ["invalid JSON", "invalid JSON"],
            "n_invalid_ids": 1,
            "usage": [fake_usage(3000, 100, 2.0, False), fake_usage(3000, 150, 0.0, True)],
        },
    }
    meta = finish_meta(meta, pred_infos, n_expected=2, now=datetime(2026, 12, 13, 16, 0))

    for key in REQUIRED_META_KEYS:
        assert key in meta, key
    assert meta["status"] == "finished"  # 2 meetings predicted, 2 expected
    assert meta["n_llm_calls"] == 3  # 1 (M1) + 2 (M2)
    assert meta["prompt_tokens"] == 7000  # 1000 + 3000 + 3000
    assert meta["completion_tokens"] == 450  # 200 + 100 + 150
    assert meta["latency_s"] == 3.5  # 1.5 + 2.0 + 0.0
    assert meta["cache_hits"] == 1  # only M2's second call
    assert meta["n_invalid_ids"] == 3  # 2 + 1
    assert meta["n_failures"] == 2  # both in M2
    assert meta["failures"][0] == {"meeting_id": "M2", "error": "invalid JSON"}


def test_meta_incomplete_when_meetings_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    cfg = load_run_config(BASE_RUN_CONFIG)
    meta = start_meta(cfg, "RUN1", BASE_RUN_CONFIG, {"commit": "abc", "dirty": False}, allow_dirty=False)
    pred_infos = {"M1": {"failures": [], "n_invalid_ids": 0, "usage": []}}
    meta = finish_meta(meta, pred_infos, n_expected=20)  # 1 of 20 meetings predicted
    assert meta["status"] == "incomplete"


# --- git dirty-tree check -------------------------------------------------------------------------


def run_git(repo: Path, *args: str) -> None:
    """Run a git command in ``repo`` with a fixed identity (no global config needed)."""
    command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args]
    subprocess.run(command, cwd=repo, check=True, capture_output=True)


def test_git_clean_then_dirty(tmp_path: Path) -> None:
    run_git(tmp_path, "init")
    (tmp_path / "a.txt").write_text("a")
    run_git(tmp_path, "add", "a.txt")
    run_git(tmp_path, "commit", "-m", "first")

    clean = git_info(tmp_path)
    assert clean["dirty"] is False
    assert len(clean["commit"]) == 40
    check_clean_tree(clean, allow_dirty=False)  # does not raise

    (tmp_path / "new.txt").write_text("untracked")
    dirty = git_info(tmp_path)
    assert dirty["dirty"] is True
    with pytest.raises(RuntimeError, match="--allow-dirty"):
        check_clean_tree(dirty, allow_dirty=False)
    check_clean_tree(dirty, allow_dirty=True)  # does not raise


def test_git_outside_repo(tmp_path: Path) -> None:
    assert git_info(tmp_path) == {"commit": None, "dirty": True}


# --- scoring folders ------------------------------------------------------------------------------


def test_scoring_twice_creates_s01_then_s02(tmp_path: Path) -> None:
    run_dir = tmp_path / "RUN1"
    run_dir.mkdir()

    first_id = next_score_id(run_dir, "v001", "greedy")
    assert first_id == "s01_v001_greedy"
    first_dir = create_score_dir(run_dir, first_id)
    (first_dir / "metrics.json").write_text('{"first": true}')

    second_id = next_score_id(run_dir, "v001", "greedy")
    assert second_id == "s02_v001_greedy"
    create_score_dir(run_dir, second_id)

    assert (first_dir / "metrics.json").read_text() == '{"first": true}'  # s01 untouched


def test_score_id_after_gap_and_other_prompt(tmp_path: Path) -> None:
    (tmp_path / "scores" / "s01_v001_greedy").mkdir(parents=True)
    (tmp_path / "scores" / "s03_v002_greedy").mkdir()
    # highest existing number is 03 -> next is 04, whatever the prompt version
    assert next_score_id(tmp_path, "v001", "greedy") == "s04_v001_greedy"


def test_score_dir_never_overwritten(tmp_path: Path) -> None:
    create_score_dir(tmp_path, "s01_v001_greedy")
    with pytest.raises(FileExistsError, match="not overwriting"):
        create_score_dir(tmp_path, "s01_v001_greedy")


# --- results.csv ----------------------------------------------------------------------------------


def fake_scores(tp: int, n_gold: int, n_pred: int, p: float, r: float, f1: float) -> dict[str, Any]:
    """One metrics.json group."""
    return {"tp": tp, "n_gold": n_gold, "n_pred": n_pred, "p": p, "r": r, "f1": f1}


def fake_results_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(meta, score_meta, metrics) with hand-picked numbers."""
    meta = {
        "pred_run_id": "2026-12-13_1530_exp01_zero_shot_ami_test_Qwen2.5-7B-Instruct",
        "task": "B-standard-baseline",
        "experiment": "exp01_zero_shot_ami_test",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "prompt_version": "v001",
        "split": "test",
    }
    score_meta = {
        "score_id": "s01_v001_greedy",
        "judge_model": "judge-model",
        "judge_prompt_version": "v001",
        "matching": "greedy",
        "scored_at": "2026-12-14T09:00:00",
    }
    metrics = {
        "action_items": fake_scores(1, 2, 2, 0.5, 0.5, 0.5),
        "decisions": fake_scores(2, 3, 3, 2 / 3, 2 / 3, 2 / 3),
        "problems": fake_scores(0, 1, 0, 0.0, 0.0, 0.0),
        # overall: TP = 1+2+0 = 3, n_gold = 2+3+1 = 6, n_pred = 2+3+0 = 5
        #          P = 3/5 = 0.6, R = 3/6 = 0.5, F1 = 2*0.6*0.5/(0.6+0.5) = 0.6/1.1 = 0.5454...
        "overall": fake_scores(3, 6, 5, 0.6, 0.5, 0.6 / 1.1),
        "evidence_micro": fake_scores(4, 8, 5, 0.8, 0.5, 0.8 / 1.3),
        "evidence_macro": {"n_pairs": 3, "p": 0.7, "r": 0.6, "f1": 0.62},
        "n_evidence_pairs_excluded": 0,
        "n_invalid_ids": 3,
    }
    return meta, score_meta, metrics


def test_results_row_values() -> None:
    meta, score_meta, metrics = fake_results_inputs()
    row = results_row(meta, score_meta, metrics)
    assert sorted(row) == sorted(RESULTS_COLUMNS)
    assert row["task"] == "B-standard-baseline"
    assert row["experiment"] == "exp01_zero_shot_ami_test"
    assert row["extraction_prompt_version"] == "v001"
    assert row["decisions_f1"] == 0.6667  # 2/3 = 0.66666... rounded to 4 decimals
    assert row["overall_f1"] == 0.5455  # 0.6/1.1 = 0.545454... rounded to 4 decimals
    assert row["evidence_micro_f1"] == 0.6154  # 0.8/1.3 = 0.615384... rounded to 4 decimals
    assert row["evidence_macro_f1"] == 0.62
    assert row["invalid_ids"] == 3
    assert row["date"] == "2026-12-14"


def read_csv_rows(path: Path) -> list[list[str]]:
    """All rows of a CSV file, header included."""
    rows: list[list[str]] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            rows.append(row)
    return rows


def test_results_csv_header_once_one_row_per_scoring(tmp_path: Path) -> None:
    csv_path = tmp_path / "results" / "results.csv"
    meta, score_meta, metrics = fake_results_inputs()

    append_results_row(csv_path, results_row(meta, score_meta, metrics))
    score_meta["score_id"] = "s02_v001_greedy"
    append_results_row(csv_path, results_row(meta, score_meta, metrics))

    rows = read_csv_rows(csv_path)
    assert len(rows) == 3  # 1 header + 2 scorings
    assert rows[0] == RESULTS_COLUMNS
    score_id_col = RESULTS_COLUMNS.index("score_id")
    assert rows[1][score_id_col] == "s01_v001_greedy"
    assert rows[2][score_id_col] == "s02_v001_greedy"


def test_results_csv_header_only_file_is_reused(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(",".join(RESULTS_COLUMNS) + "\n")  # as committed in results/
    meta, score_meta, metrics = fake_results_inputs()
    append_results_row(csv_path, results_row(meta, score_meta, metrics))
    assert len(read_csv_rows(csv_path)) == 2  # header + 1 row


def test_results_csv_wrong_header_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    csv_path.write_text("some,other,header\n")
    meta, score_meta, metrics = fake_results_inputs()
    with pytest.raises(ValueError, match="header does not match"):
        append_results_row(csv_path, results_row(meta, score_meta, metrics))
