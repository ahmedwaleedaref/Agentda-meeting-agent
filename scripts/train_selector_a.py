"""Train the S1 selector (Design A) and save the best epoch's weights and dev scores.

Usage:
    uv run python scripts/train_selector_a.py --config configs/base/selector_a.yaml
    uv run python scripts/train_selector_a.py --config tasks/<task>/experiments/<exp>/config.yaml --seed 43

Creates ``runs/selector_a/<run_id>/`` (see ``agentda.selector_a.runs``). Refuses a dirty git tree unless
``--allow-dirty``. Two GPUs: start one run per GPU with ``CUDA_VISIBLE_DEVICES=0`` / ``=1``.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from transformers import set_seed

from agentda.loaders.ami import load_split
from agentda.runs import check_clean_tree, git_info, now_iso, write_json
from agentda.selector_a.config import load_config
from agentda.selector_a.dataset import WindowDataset
from agentda.selector_a.model import load_model
from agentda.selector_a.runs import create_run_dir, make_run_id, start_meta
from agentda.selector_a.train import make_loader, positive_weight, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="overrides train.seed")
    parser.add_argument("--runs-root", type=Path, default=Path("runs/selector_a"))
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git = git_info()
    check_clean_tree(git, args.allow_dirty)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.train.seed = args.seed
    run_id = make_run_id(args.config, cfg, cfg.train.seed, datetime.now())
    run_dir = create_run_dir(args.runs_root, run_id, args.config)
    meta = start_meta(cfg, run_id, args.config, cfg.train.seed, git, args.allow_dirty)
    write_json(run_dir / "meta.json", meta)
    print(f"new run: {run_dir}")

    set_seed(cfg.train.seed)  # python, numpy and torch: same seed -> same head init, dropout and batches
    model, tokenizer = load_model(cfg.model.encoder, cfg.model.grad_checkpointing)
    datasets = {}
    for split in (cfg.dataset.train_split, cfg.dataset.val_split):
        meeting_ids = load_split(cfg.dataset.split_file, split)
        datasets[split] = WindowDataset(cfg.dataset.root, meeting_ids, cfg.window.k, cfg.window.strip_markers)
    train_set = datasets[cfg.dataset.train_split]
    dev_set = datasets[cfg.dataset.val_split]
    pos_weight = cfg.train.pos_weight if cfg.train.pos_weight is not None else positive_weight(train_set)
    print(f"train {len(train_set)} windows, dev {len(dev_set)} windows, pos_weight {pos_weight:.2f}")

    train_loader = make_loader(train_set, tokenizer, cfg, shuffle=True)
    dev_loader = make_loader(dev_set, tokenizer, cfg, shuffle=False)
    with (run_dir / "history.jsonl").open("a", encoding="utf-8") as history:

        def on_log(line: dict) -> None:
            print(line, flush=True)
            history.write(json.dumps(line) + "\n")
            history.flush()

        best = train(model, train_loader, dev_loader, cfg.train, pos_weight, on_log)

    model.load_state_dict(best["state"])
    model.half().save_pretrained(run_dir / "model")  # fp16 on disk: half the size; load_model reads it back as fp32
    tokenizer.save_pretrained(run_dir / "model")
    write_json(run_dir / "scores" / f"{cfg.dataset.val_split}.json", best["dev_scores"])
    meta.update({
        "status": "finished",
        "finished": now_iso(),
        "pos_weight": pos_weight,
        "n_train": len(train_set),
        "n_dev": len(dev_set),
        "best_epoch": best["best_epoch"],
        "best_dev_ap": best["best_dev_ap"],
        "train_windows_shortened": train_loader.collate_fn.n_shortened,
    })
    write_json(run_dir / "meta.json", meta)
    print(f"done: best epoch {best['best_epoch']}, dev AP {best['best_dev_ap']:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()
