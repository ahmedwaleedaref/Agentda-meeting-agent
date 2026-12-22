"""Score a selector run: utterance-level P / R / F1 of "yes" against the union of gold evidence IDs.

Usage:
    uv run python scripts/score_selector.py --run runs/selector/<run_id>

Per seed: the threshold for the target recall is chosen on dev (metrics.threshold_for_recall), then
P / R / F1 at that threshold, recall by item type / position / distance, and the random baseline at the
same budget. Writes scores/<score_id>/metrics.json and one row per seed to results/selector.csv.
No LLM, no judge: separate from scripts/score.py and results/results.csv.
Scaffold only.
"""


def main() -> None:
    """Read the run's predictions (predictions.load_predictions) and gold, compute metrics.py, write the results."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
