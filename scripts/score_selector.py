"""Score a selector run's predictions on a split, at the threshold picked on its val split.

Usage:
    uv run python scripts/score_selector.py --run runs/<run_id> --split dev
    uv run python scripts/score_selector.py --run runs/<run_id> --split test

The threshold is always picked on the run's val split (``dataset.val_split``, e.g. dev) as the highest one
that reaches ``score.target_recall`` there, then applied unchanged to ``--split``.
Writes ``<run>/scores/sNN_<split>/{score_meta.json, metrics.json}`` and appends a row to results/selector.csv.
"""

import argparse
from pathlib import Path

from agentda.loaders.ami import load_ann, load_meeting, load_split
from agentda.runs import git_info, now_iso, read_json, write_json
from agentda.selector.config import load_selector_config
from agentda.selector.gold import evidence_groups, selector_labels
from agentda.selector.metrics import MeetingScores, evaluate
from agentda.selector.runs import (
    append_selector_results_row,
    next_selector_score_id,
    read_predictions,
    selector_results_row,
)
from agentda.selector.threshold import pick_threshold

RESULTS_CSV = Path("results/selector.csv")


def load_scored_meetings(run_dir: Path, split: str, split_file: str, root: Path) -> list[MeetingScores]:
    """Gold labels, gold groups and predicted scores of every meeting of ``split``."""
    meetings: list[MeetingScores] = []
    for meeting_id in load_split(split_file, split):
        pred_path = run_dir / "predictions" / split / f"{meeting_id}.jsonl"
        if not pred_path.exists():
            raise FileNotFoundError(f"no prediction for {meeting_id}: run scripts/predict_selector.py first")
        meeting = load_meeting(root / meeting_id)
        ann = load_ann(root / meeting_id)
        label_of = selector_labels(meeting, ann)
        utt_ids, scores = read_predictions(pred_path)
        labels: list[int] = []
        for utterance, utt_id in zip(meeting.utterances, utt_ids, strict=True):
            if utterance.id != utt_id:
                raise ValueError(f"{pred_path}: utterance order differs from the transcript at {utt_id}")
            labels.append(label_of[utt_id])
        meetings.append(MeetingScores(meeting_id, utt_ids, labels, scores, evidence_groups(ann)))
    return meetings


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()

    meta = read_json(args.run / "meta.json")
    if meta["status"] != "finished":
        raise SystemExit(f"{args.run} has status {meta['status']!r}; only finished runs are scored")
    cfg = load_selector_config(args.run / "config.yaml")
    root = Path(cfg.dataset.root)

    val_meetings = load_scored_meetings(args.run, cfg.dataset.val_split, cfg.dataset.split_file, root)
    val_scores: list[float] = []
    val_labels: list[int] = []
    for meeting in val_meetings:
        val_scores.extend(meeting.scores)
        val_labels.extend(meeting.labels)
    threshold = pick_threshold(val_scores, val_labels, cfg.score.target_recall)

    meetings = load_scored_meetings(args.run, args.split, cfg.dataset.split_file, root)
    metrics = evaluate(meetings, threshold, cfg.score.budgets)

    score_id = next_selector_score_id(args.run, args.split)
    score_dir = args.run / "scores" / score_id
    score_dir.mkdir(parents=True)
    git = git_info()
    score_meta = {
        "run_id": meta["run_id"],
        "score_id": score_id,
        "split": args.split,
        "threshold_split": cfg.dataset.val_split,
        "target_recall": cfg.score.target_recall,
        "threshold": threshold,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "scored_at": now_iso(),
    }
    write_json(score_dir / "score_meta.json", score_meta)
    write_json(score_dir / "metrics.json", metrics)
    append_selector_results_row(RESULTS_CSV, selector_results_row(meta, score_meta, metrics))
    print(
        f"{score_id}: threshold {threshold:.4f} (from {cfg.dataset.val_split}) | "
        f"P {metrics['p']:.3f} R {metrics['r']:.3f} F1 {metrics['f1']:.3f} AP {metrics['average_precision']:.3f} | "
        f"selected {metrics['selected_fraction']:.1%} | random floor R {metrics['random_floor_r']:.3f} | "
        f"pair recall {metrics['pair_recall']:.3f}"
    )


if __name__ == "__main__":
    main()
