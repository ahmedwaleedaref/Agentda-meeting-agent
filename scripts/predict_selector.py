"""Score every utterance of a split with a trained selector run.

Usage:
    uv run python scripts/predict_selector.py --run runs/<run_id> --split pilot
    uv run python scripts/predict_selector.py --run runs/<run_id> --split test --allow-test

Writes ``<run>/predictions/<split>/<meeting_id>.jsonl``; meetings already predicted are skipped.
The test split is scored only with ``--allow-test``: tune on dev, run test once per final setup.
"""

import argparse
from pathlib import Path

import torch

from agentda.loaders.ami import load_split
from agentda.runs import read_json
from agentda.selector.config import load_selector_config
from agentda.selector.data import load_examples, tokenize_examples
from agentda.selector.model import build_model
from agentda.selector.runs import write_predictions
from agentda.selector.train import predict_meeting


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--allow-test", action="store_true", help="needed to predict the test split")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("the test split needs --allow-test")
    meta = read_json(args.run / "meta.json")
    if meta["status"] != "finished":
        raise SystemExit(f"{args.run} has status {meta['status']!r}; only finished runs are predicted")
    cfg = load_selector_config(args.run / "config.yaml")
    cfg.train.seed = meta["seed"]

    model, tokenizer = build_model(cfg.model)
    state = torch.load(args.run / "best.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    for name in missing:
        if not name.startswith("encoder.") or meta["encoder_in_checkpoint"]:
            raise RuntimeError(f"best.pt has no weights for {name}")
    if unexpected:
        raise RuntimeError(f"best.pt has unknown weights: {unexpected[:5]}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    meeting_ids = load_split(cfg.dataset.split_file, args.split)
    out_dir = args.run / "predictions" / args.split
    todo: list[str] = []
    for meeting_id in meeting_ids:
        if (out_dir / f"{meeting_id}.jsonl").exists():
            print(f"{meeting_id}: already predicted, skipping")
        else:
            todo.append(meeting_id)
    examples = load_examples(Path(cfg.dataset.root), todo, cfg.model.max_speakers, cfg.model.strip_markers)
    tokenize_examples(examples, tokenizer, cfg.model.max_tokens)
    for number, example in enumerate(examples, start=1):
        scores = predict_meeting(model, example, cfg, tokenizer.pad_token_id, device)
        write_predictions(out_dir / f"{example.meeting_id}.jsonl", example.utt_ids, scores)
        print(f"[{number}/{len(examples)}] {example.meeting_id}: {len(scores)} utterances")


if __name__ == "__main__":
    main()
