"""Score a selector run: threshold from dev, all S1 metrics on a split, one row in ``results/selector_a.csv``.

Usage:
    uv run python scripts/score_selector_a.py --run runs/selector_a/<run_id> --split dev
    uv run python scripts/score_selector_a.py --run runs/selector_a/<run_id> --split test   # once, at the end

Needs ``<run>/scores/dev.json`` (written by training) and ``<run>/scores/<split>.json`` (predict_selector_a.py).
The threshold is always picked on dev, never on the split being scored. Writes ``<run>/metrics/<split>.json`` once.
"""

import argparse
import csv
import json
from pathlib import Path

from agentda.loaders.ami import load_ann, load_meeting, load_split
from agentda.runs import git_info, now_iso, read_json, write_json
from agentda.selector_a.config import SelectorConfig, load_config
from agentda.selector_a.dataset import clean_text
from agentda.selector_a.labels import evidence_groups, selector_labels
from agentda.selector_a.metrics import MeetingScores, evaluate, pick_threshold

RESULTS = Path("results/selector_a.csv")
COLUMNS = (
    "run_id", "experiment", "encoder", "k", "seed", "split", "threshold_split", "target_recall", "threshold",
    "p", "r", "f1", "average_precision", "selected_fraction", "random_floor_r", "pair_recall", "r_at_budget",
    "recall_suggest", "recall_short", "date",
)


def load_meeting_scores(folder: Path, scores: dict[str, float]) -> MeetingScores:
    """Gold labels, groups, dialogue-act labels and word counts of one meeting, next to the model's scores."""
    meeting = load_meeting(folder)
    ann = load_ann(folder)
    da_label: dict[str, str] = {}
    for act in json.loads((folder / "dialogueActs.json").read_text(encoding="utf-8")):
        da_label[act["id"]] = str(act.get("label"))
    utt_ids: list[str] = []
    score_list: list[float] = []
    da_labels: list[str] = []
    n_words: list[int] = []
    for utterance in meeting.utterances:
        utt_ids.append(utterance.id)
        score_list.append(scores[utterance.id])
        da_labels.append(da_label[utterance.id])
        n_words.append(len(clean_text(utterance.text, strip_markers=True).split()))
    return MeetingScores(utt_ids, selector_labels(meeting, ann), score_list, evidence_groups(ann), da_labels, n_words)


def load_split_scores(cfg: SelectorConfig, run: Path, split: str) -> list[MeetingScores]:
    """Every meeting of ``split`` with the run's scores for it."""
    scores = read_json(run / "scores" / f"{split}.json")
    meetings: list[MeetingScores] = []
    for meeting_id in load_split(cfg.dataset.split_file, split):
        meetings.append(load_meeting_scores(Path(cfg.dataset.root) / meeting_id, scores))
    return meetings


def results_row(meta: dict, split: str, cfg: SelectorConfig, metrics: dict) -> dict:
    """One results.csv row."""
    budgets: list[str] = []
    for fraction, recall in metrics["r_at_budget"].items():
        budgets.append(f"{fraction}:{recall:.4f}")
    row = {
        "run_id": meta["run_id"], "experiment": meta["experiment"], "encoder": meta["encoder"], "k": meta["k"],
        "seed": meta["seed"], "split": split, "threshold_split": cfg.dataset.val_split,
        "target_recall": cfg.score.target_recall, "threshold": round(metrics["threshold"], 6),
        "r_at_budget": " ".join(budgets), "recall_suggest": round(metrics["recall_suggest"]["recall"], 4),
        "recall_short": round(metrics["recall_short"]["recall"], 4), "date": now_iso()[:10],
    }
    for name in ("p", "r", "f1", "average_precision", "selected_fraction", "random_floor_r", "pair_recall"):
        row[name] = round(metrics[name], 4)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    out = args.run / "metrics" / f"{args.split}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; a split is scored once")
    meta = read_json(args.run / "meta.json")
    cfg = load_config(args.run / "config.yaml")

    dev = load_split_scores(cfg, args.run, cfg.dataset.val_split)
    dev_scores: list[float] = []
    dev_labels: list[int] = []
    for m in dev:
        dev_scores.extend(m.scores)
        dev_labels.extend(m.labels)
    threshold = pick_threshold(dev_scores, dev_labels, cfg.score.target_recall)
    meetings = dev if args.split == cfg.dataset.val_split else load_split_scores(cfg, args.run, args.split)
    metrics = evaluate(meetings, threshold, cfg.score.budgets)

    metrics["score_meta"] = {"split": args.split, "threshold_split": cfg.dataset.val_split,
                             "target_recall": cfg.score.target_recall, "git_commit": git_info()["commit"],
                             "date": now_iso()}
    write_json(out, metrics)
    is_new = not args.results.exists()
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(results_row(meta, args.split, cfg, metrics))
    print(f"{args.split}: threshold {threshold:.4f}  P {metrics['p']:.4f}  R {metrics['r']:.4f}  "
          f"AP {metrics['average_precision']:.4f}  selected {metrics['selected_fraction']:.1%}  "
          f"random floor R {metrics['random_floor_r']:.4f} -> {out}")


if __name__ == "__main__":
    main()
