"""How much gold evidence does BM25 find when the query is the gold description? No LLM.

Usage:
    uv run python scripts/retrieval_recall.py --config tasks/C-p2-b0-baseline/experiments/<exp>/config.yaml

Writes ``runs/<run_id>/``: ``config.yaml``, ``meta.json``, ``items.json`` (per gold item: the rank of every evidence
line, its position in the meeting and the menu) and ``summary.json`` (recall per menu size, by type and position).
Refuses to run on a dirty git tree unless ``--allow-dirty`` is passed.
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agentda.loaders.ami import load_ann, load_meeting, load_split
from agentda.retrieval import build_index, evidence_ranks, rank_lines, recall_at
from agentda.runs import (
    DatasetConfig,
    check_clean_tree,
    git_info,
    load_yaml,
    make_pred_run_id,
    now_iso,
    task_and_experiment,
    write_json,
)
from agentda.schema.meeting_ann import ITEM_TYPES

N_BINS = 5  # evidence position: the meeting is cut into five equal parts, counted in lines


class RecallConfig(BaseModel):
    """Which meetings to search, and which menu sizes to measure."""

    name: str
    dataset: DatasetConfig
    top_k: list[int]


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="experiment config YAML")
    parser.add_argument("--allow-dirty", action="store_true", help="allow running on a dirty git tree")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="where the run folder is created")
    return parser.parse_args()


def search_meeting(folder: Path, menu_size: int) -> list[dict[str, Any]]:
    """Search one meeting with every gold description; one record per gold item."""
    meeting = load_meeting(folder)
    index = build_index(meeting)
    line_number: dict[str, int] = {}
    for number, utterance in enumerate(meeting.utterances):
        line_number[utterance.id] = number

    ann = load_ann(folder)
    records: list[dict[str, Any]] = []
    for item_type in ITEM_TYPES:
        for item in getattr(ann, item_type):
            ranked = rank_lines(index, meeting, item.desc)
            bins: list[int] = []
            for utterance_id in item.evidence:
                bins.append(line_number[utterance_id] * N_BINS // len(meeting.utterances))
            records.append(
                {
                    "meeting_id": meeting.id,
                    "type": item_type,
                    "desc": item.desc,
                    "evidence": item.evidence,
                    "ranks": evidence_ranks(item.evidence, ranked),
                    "bins": bins,
                    "menu": ranked[:menu_size],
                }
            )
    return records


def recall_row(rank_lists: list[list[int | None]], top_k: list[int]) -> dict[str, Any]:
    """Recall per menu size: over all evidence lines, as a mean over items, and the best a menu of that size allows."""
    all_ranks: list[int | None] = []
    for ranks in rank_lists:
        all_ranks.extend(ranks)
    row: dict[str, Any] = {"n_items": len(rank_lists), "n_lines": len(all_ranks), "no_shared_word": all_ranks.count(None)}
    for k in top_k:
        item_recall_sum = 0.0
        best_possible = 0
        for ranks in rank_lists:
            item_recall_sum += recall_at(ranks, k)
            best_possible += min(len(ranks), k)
        row[f"recall@{k}"] = recall_at(all_ranks, k)
        row[f"item_mean_recall@{k}"] = item_recall_sum / len(rank_lists)
        row[f"best_possible@{k}"] = best_possible / len(all_ranks)
    return row


def summarise(records: list[dict[str, Any]], top_k: list[int]) -> dict[str, Any]:
    """Recall over all items, per type, and per position of the evidence line. Items without evidence are left out."""
    summary: dict[str, Any] = {"items_without_evidence": 0}
    overall: list[list[int | None]] = []
    by_type: dict[str, list[list[int | None]]] = {}
    by_bin: dict[int, list[int | None]] = {}
    for record in records:
        if not record["ranks"]:
            summary["items_without_evidence"] += 1
            continue
        overall.append(record["ranks"])
        by_type.setdefault(record["type"], []).append(record["ranks"])
        for rank, bin_number in zip(record["ranks"], record["bins"], strict=True):
            by_bin.setdefault(bin_number, []).append(rank)

    summary["overall"] = recall_row(overall, top_k)
    summary["by_type"] = {}
    for item_type in by_type:
        summary["by_type"][item_type] = recall_row(by_type[item_type], top_k)
    summary["by_position"] = []
    for bin_number in sorted(by_bin):
        row: dict[str, Any] = {"part": bin_number + 1, "n_lines": len(by_bin[bin_number])}
        for k in top_k:
            row[f"recall@{k}"] = recall_at(by_bin[bin_number], k)
        summary["by_position"].append(row)
    return summary


def main() -> None:
    """Entry point."""
    args = parse_args()
    git = git_info()
    check_clean_tree(git, args.allow_dirty)
    cfg = RecallConfig.model_validate(load_yaml(args.config))
    task, experiment = task_and_experiment(args.config)

    records: list[dict[str, Any]] = []
    for meeting_id in load_split(cfg.dataset.split_file, cfg.dataset.split):
        records.extend(search_meeting(Path(cfg.dataset.root) / meeting_id, max(cfg.top_k)))
    summary = summarise(records, cfg.top_k)

    now = datetime.now()
    run_dir = args.runs_root / make_pred_run_id(experiment or cfg.name, "bm25", now)
    run_dir.mkdir(parents=True)
    shutil.copyfile(args.config, run_dir / "config.yaml")
    meta = {"task": task, "experiment": experiment, "git_commit": git["commit"], "git_dirty": git["dirty"]}
    meta["run_at"] = now_iso(now)
    write_json(run_dir / "meta.json", meta)
    write_json(run_dir / "items.json", records)
    write_json(run_dir / "summary.json", summary)
    for k in cfg.top_k:
        overall = summary["overall"]
        print(f"recall@{k}: {overall[f'recall@{k}']:.1%} (best possible {overall[f'best_possible@{k}']:.1%})")
    print(f"done: {len(records)} gold items -> {run_dir}")


if __name__ == "__main__":
    main()
