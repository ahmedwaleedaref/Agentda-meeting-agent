"""Train the S1 hierarchical selector (Design B) and write its val-split predictions.

Usage:
    uv run python scripts/train_selector.py --config tasks/<task>/experiments/<exp>/config.yaml
    uv run python scripts/train_selector.py --config ... --seed 43          # override train.seed (recorded)

Creates ``runs/<run_id>/`` (see ``agentda.selector.runs``): config copy, meta.json, history.jsonl,
best.pt and ``predictions/<val split>/`` from the best epoch. A run is not resumed: an interrupted run is
left as ``status: running`` and started again as a new run.

Refuses to run on a dirty git tree unless ``--allow-dirty`` is passed.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch

from agentda.loaders.ami import load_split
from agentda.runs import check_clean_tree, git_info, now_iso, read_json, write_json
from agentda.selector.config import load_selector_config
from agentda.selector.data import load_examples, positive_weight, tokenize_examples
from agentda.selector.model import build_model
from agentda.selector.runs import (
    create_selector_run_dir,
    make_selector_run_id,
    selector_config_name,
    selector_start_meta,
    write_predictions,
)
from agentda.selector.train import train_selector


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="selector config YAML")
    parser.add_argument("--seed", type=int, default=None, help="overrides train.seed")
    parser.add_argument("--allow-dirty", action="store_true", help="allow running on a dirty git tree")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="where run folders are created")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    git = git_info()
    check_clean_tree(git, args.allow_dirty)

    cfg = load_selector_config(args.config)
    if args.seed is not None:
        cfg.train.seed = args.seed
    now = datetime.now()
    run_id = make_selector_run_id(selector_config_name(args.config, cfg), cfg.train.seed, now)
    run_dir = create_selector_run_dir(args.runs_root, run_id, args.config)
    meta = selector_start_meta(cfg, run_id, args.config, git, args.allow_dirty, now)
    write_json(run_dir / "meta.json", meta)
    print(f"new run: {run_dir}")

    history_path = run_dir / "history.jsonl"

    def on_log(line: dict) -> None:
        """Print a log line and append it to history.jsonl at once."""
        print(json.dumps(line))
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    def on_best(state: dict[str, torch.Tensor]) -> None:
        """Save the best epoch's weights."""
        torch.save(state, run_dir / "best.pt")

    root = Path(cfg.dataset.root)
    train_ids = load_split(cfg.dataset.split_file, cfg.dataset.train_split)
    val_ids = load_split(cfg.dataset.split_file, cfg.dataset.val_split)
    train_examples = load_examples(root, train_ids, cfg.model.max_speakers, cfg.model.strip_markers)
    val_examples = load_examples(root, val_ids, cfg.model.max_speakers, cfg.model.strip_markers)
    pos_weight = cfg.train.pos_weight
    if pos_weight is None:
        pos_weight = positive_weight(train_examples)

    model, tokenizer = build_model(cfg.model)
    tokenize_examples(train_examples, tokenizer, cfg.model.max_tokens)
    tokenize_examples(val_examples, tokenizer, cfg.model.max_tokens)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_trainable = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            n_trainable += parameter.numel()
    on_log({
        "event": "start",
        "device": str(device),
        "train_meetings": len(train_examples),
        "val_meetings": len(val_examples),
        "pos_weight": pos_weight,
        "trainable_parameters": n_trainable,
    })

    started = time.time()
    best_epoch, val_scores = train_selector(
        model, train_examples, val_examples, cfg, tokenizer.pad_token_id, device, pos_weight, on_log, on_best
    )
    for example in val_examples:
        out_path = run_dir / "predictions" / cfg.dataset.val_split / f"{example.meeting_id}.jsonl"
        write_predictions(out_path, example.utt_ids, val_scores[example.meeting_id])

    meta = read_json(run_dir / "meta.json")
    meta["status"] = "finished"
    meta["finished_at"] = now_iso()
    meta["train_seconds"] = round(time.time() - started, 1)
    meta["best_epoch"] = best_epoch
    meta["pos_weight"] = pos_weight
    meta["trainable_parameters"] = n_trainable
    meta["encoder_in_checkpoint"] = not cfg.model.freeze_encoder
    meta["device"] = str(device)
    write_json(run_dir / "meta.json", meta)
    print(f"done: best epoch {best_epoch} -> {run_dir}")


if __name__ == "__main__":
    main()
