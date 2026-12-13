"""Score a prediction run against gold annotations.

Usage:
    uv run python scripts/score.py --run runs/<pred_run_id> --judge-config configs/base/judge.yaml

Reads the run's predictions and the gold annotations, then writes a NEW scoring folder
``runs/<pred_run_id>/scores/<score_id>/`` (score_id = sNN_<judge prompt version>_<matching>) with
``score_meta.json``, ``matches/<meeting_id>.json`` and ``metrics.json``, and appends one row to
``results/results.csv``. Existing scoring folders are never overwritten. Never calls the extraction
model, so the same predictions can be scored again (new judge, new matching, metric fix).
"""

import argparse
from pathlib import Path
from typing import Any

from agentda.eval.eval_meet_ann import evaluate
from agentda.loaders.ami import load_ann_with_counts, load_meeting, load_split, validate_ann
from agentda.runs import (
    append_results_row,
    build_score_meta,
    create_score_dir,
    git_info,
    load_judge_config,
    load_run_config,
    next_score_id,
    prompt_version,
    read_json,
    results_row,
    write_json,
)
from agentda.schema import MeetingAnn

KNOWN_MATCHING = {"greedy"}


def parse_args() -> argparse.Namespace:
    """Command-line arguments: ``--run`` and ``--judge-config`` (required), ``--results``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="prediction run folder")
    parser.add_argument("--judge-config", type=Path, required=True, help="judge config YAML")
    parser.add_argument("--results", type=Path, default=Path("results/results.csv"), help="results table to append to")
    return parser.parse_args()


def load_gold_and_predictions(
    run_dir: Path, root: Path, meeting_ids: list[str]
) -> tuple[dict[str, MeetingAnn], dict[str, MeetingAnn], dict[str, dict[str, Any]], dict[str, int]]:
    """Load gold annotations and predictions for every meeting, validating both against the transcript.

    Returns ``(gold_anns, pred_anns, pred_infos, gold_counts)``.
    """
    gold_anns: dict[str, MeetingAnn] = {}
    pred_anns: dict[str, MeetingAnn] = {}
    pred_infos: dict[str, dict[str, Any]] = {}
    gold_counts = {"placeholders_dropped": 0, "unlinked_items": 0}

    for meeting_id in meeting_ids:
        meeting = load_meeting(root / meeting_id)

        gold, counts = load_ann_with_counts(root / meeting_id)
        validate_ann(gold, meeting)
        gold_anns[meeting_id] = gold
        gold_counts["placeholders_dropped"] += counts["placeholders_dropped"]
        gold_counts["unlinked_items"] += counts["unlinked_items"]

        pred = MeetingAnn.model_validate(read_json(run_dir / "predictions" / f"{meeting_id}.json"))
        validate_ann(pred, meeting)
        pred_anns[meeting_id] = pred
        pred_infos[meeting_id] = read_json(run_dir / "pred_info" / f"{meeting_id}.json")

    return gold_anns, pred_anns, pred_infos, gold_counts


def main() -> None:
    """Entry point."""
    args = parse_args()
    run_dir: Path = args.run
    meta = read_json(run_dir / "meta.json")
    if meta["status"] != "finished":
        raise RuntimeError(f"{run_dir}: prediction run is {meta['status']!r}, not 'finished'; resume it first")

    cfg = load_run_config(run_dir / "config.yaml")
    judge_cfg = load_judge_config(args.judge_config)
    if judge_cfg.matching not in KNOWN_MATCHING:
        raise ValueError(f"unknown matching method {judge_cfg.matching!r}; known: {sorted(KNOWN_MATCHING)}")

    meeting_ids = load_split(cfg.dataset.split_file, cfg.dataset.split)
    gold_anns, pred_anns, pred_infos, gold_counts = load_gold_and_predictions(
        run_dir, Path(cfg.dataset.root), meeting_ids
    )

    # Compute everything first; the scoring folder is created only after evaluation succeeded.
    metrics, matches = evaluate(gold_anns, pred_anns, judge_cfg, pred_infos)
    metrics["gold_placeholders_dropped"] = gold_counts["placeholders_dropped"]
    metrics["gold_unlinked_items"] = gold_counts["unlinked_items"]

    score_id = next_score_id(run_dir, prompt_version(judge_cfg.prompt), judge_cfg.matching)
    score_dir = create_score_dir(run_dir, score_id)
    score_meta = build_score_meta(judge_cfg, args.judge_config, meta["pred_run_id"], score_id, git_info())
    write_json(score_dir / "score_meta.json", score_meta)
    for meeting_id in meeting_ids:
        write_json(score_dir / "matches" / f"{meeting_id}.json", matches[meeting_id])
    write_json(score_dir / "metrics.json", metrics)

    append_results_row(args.results, results_row(meta, score_meta, metrics))
    print(f"scored: {score_dir}")
    print(f"overall F1 = {metrics['overall']['f1']:.4f}  (row appended to {args.results})")


if __name__ == "__main__":
    main()
