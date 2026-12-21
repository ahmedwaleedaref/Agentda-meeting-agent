"""Tests for selector run folders, prediction files, score IDs, results/selector.csv and the base config."""

from datetime import datetime
from pathlib import Path

import pytest

from agentda.selector.config import load_selector_config
from agentda.selector.runs import (
    SELECTOR_RESULTS_COLUMNS,
    append_selector_results_row,
    create_selector_run_dir,
    make_selector_run_id,
    next_selector_score_id,
    read_predictions,
    selector_config_name,
    selector_results_row,
    write_predictions,
)

REPO = Path(__file__).parent.parent
BASE = REPO / "configs" / "base" / "selector_b.yaml"


def test_base_config_loads() -> None:
    cfg = load_selector_config(BASE)
    assert cfg.model.encoder == "microsoft/deberta-v3-base"
    assert cfg.dataset.val_split == "dev"
    assert cfg.train.pos_weight is None


def test_bad_pool_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(BASE.read_text(encoding="utf-8").replace("pool: mean", "pool: max"), encoding="utf-8")
    with pytest.raises(ValueError, match="pool"):
        load_selector_config(bad)


def test_run_id_and_config_name() -> None:
    cfg = load_selector_config(BASE)
    assert selector_config_name(BASE, cfg) == "selector_b"
    experiment_path = Path("tasks/H-s1-hierarchical-selector/experiments/exp01_frozen/config.yaml")
    assert selector_config_name(experiment_path, cfg) == "exp01_frozen"
    assert make_selector_run_id("exp01_frozen", 43, datetime(2026, 12, 21, 9, 5)) == "2026-12-21_0905_exp01_frozen_seed43"


def test_run_dir_is_never_overwritten(tmp_path: Path) -> None:
    run_dir = create_selector_run_dir(tmp_path, "r1", BASE)
    assert (run_dir / "config.yaml").read_bytes() == BASE.read_bytes()
    with pytest.raises(FileExistsError):
        create_selector_run_dir(tmp_path, "r1", BASE)


def test_predictions_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "predictions" / "dev" / "M.jsonl"
    write_predictions(path, ["a", "b"], [0.25, 0.123456789])
    assert read_predictions(path) == (["a", "b"], [0.25, 0.123457])  # rounded to 6 decimals


def test_next_score_id(tmp_path: Path) -> None:
    assert next_selector_score_id(tmp_path, "dev") == "s01_dev"
    (tmp_path / "scores" / "s01_dev").mkdir(parents=True)
    (tmp_path / "scores" / "s04_test").mkdir()
    assert next_selector_score_id(tmp_path, "dev") == "s05_dev"


def test_results_row_and_csv(tmp_path: Path) -> None:
    meta = {"run_id": "r1", "task": "H", "experiment": "exp01", "encoder": "enc", "seed": 42}
    score_meta = {
        "score_id": "s01_dev",
        "split": "dev",
        "threshold_split": "dev",
        "target_recall": 0.9,
        "scored_at": "2026-12-21T10:00:00",
    }
    metrics = {
        "threshold": 0.3,
        "p": 0.2,
        "r": 0.9,
        "f1": 0.33333,
        "average_precision": 0.5,
        "selected_fraction": 0.1,
        "random_floor_r": 0.1,
        "pair_recall": 0.8,
        "recall_at_budget": {"0.1": 0.6, "0.2": 0.8},
    }
    row = selector_results_row(meta, score_meta, metrics)
    assert row["r_at_budget"] == "0.1:0.6000 0.2:0.8000"
    assert row["f1"] == 0.3333
    assert row["date"] == "2026-12-21"
    csv_path = tmp_path / "selector.csv"
    append_selector_results_row(csv_path, row)
    append_selector_results_row(csv_path, row)
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(SELECTOR_RESULTS_COLUMNS)
    assert len(lines) == 3


def test_train_split_is_split_by_team() -> None:
    from agentda.loaders.ami import load_split

    split_file = REPO / "splits" / "ami.json"
    series: dict[str, set[str]] = {}
    for split in ("train", "dev", "test"):
        series[split] = set()
        for meeting_id in load_split(split_file, split):
            series[split].add(meeting_id[:6])  # "ES2011b" -> "ES2011"
    assert len(load_split(split_file, "train")) == 97
    assert series["train"].isdisjoint(series["dev"])
    assert series["train"].isdisjoint(series["test"])
