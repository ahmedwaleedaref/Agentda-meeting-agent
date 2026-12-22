"""Score every utterance of a split with a trained selector run: writes ``<run>/scores/<split>.json``.

Usage:
    uv run python scripts/predict_selector_a.py --run runs/selector_a/<run_id> --split test

Uses the run's own config copy and best-epoch weights. An existing scores file is never overwritten.
"""

import argparse
from pathlib import Path

import torch

from agentda.loaders.ami import load_split
from agentda.runs import read_json, write_json
from agentda.selector_a.config import load_config
from agentda.selector_a.dataset import WindowDataset
from agentda.selector_a.model import load_model, predict
from agentda.selector_a.train import make_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()

    out = args.run / "scores" / f"{args.split}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; scores are written once")
    if read_json(args.run / "meta.json")["status"] != "finished":
        raise RuntimeError(f"{args.run} has not finished training")
    cfg = load_config(args.run / "config.yaml")
    model, tokenizer = load_model(str(args.run / "model"))
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    meeting_ids = load_split(cfg.dataset.split_file, args.split)
    dataset = WindowDataset(cfg.dataset.root, meeting_ids, cfg.window.k, cfg.window.strip_markers)
    fp16 = cfg.train.fp16 and torch.cuda.is_available()
    write_json(out, predict(model, make_loader(dataset, tokenizer, cfg, shuffle=False), fp16))
    print(f"{len(dataset)} utterances scored -> {out}")


if __name__ == "__main__":
    main()
