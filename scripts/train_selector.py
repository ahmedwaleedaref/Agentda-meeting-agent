"""Train the S1 selector (design A) on the train split, pick the best epoch on dev, write dev predictions.

Usage (needs the selector extra: ``uv sync --extra selector``):
    uv run python scripts/train_selector.py --config configs/base/selector_ami.yaml
    uv run python scripts/train_selector.py --config tasks/H-p1-s1-selector/experiments/<exp>/config.yaml

One folder per seed under ``runs/selector/<run_id>/seed<NN>/``: config.yaml, history.jsonl, predictions.jsonl
(dev, best epoch), train_info.json (selected epoch, truncation counts). Scoring is scripts/score_selector.py.
Selector runs never go through predict.py / score.py, and their numbers go to results/selector.csv.

train_one_seed is ported from smi/scripts/trial_run.py run_stage (C1/encoder-baseline @ 1fefa4d): SETTINGS
became cfg.train ; the hierarchical-cascade arguments (label_map, keep_labels) are dropped. The rest is a stub.
"""

import json
import math
from pathlib import Path

import torch
from transformers import set_seed

from agentda.schema import Meeting
from agentda.selector.config import SelectorConfig
from agentda.selector.loader import build_dataloader
from agentda.selector.model import build_optimizer, build_scheduler, load_model_and_tokenizer, train


def load_split_meetings(cfg: SelectorConfig, split: str) -> tuple[list[Meeting], dict[str, int], dict[str, str]]:
    """Load every meeting of ``split`` (sorted by id) and its gold.

    returns (meetings, labels = {utterance id: label index}, gold = {utterance id: label name})
    built with loaders.ami.load_meeting / load_ann and selector.labels.utterance_labels.
    """
    raise NotImplementedError


def train_one_seed(
    cfg: SelectorConfig,
    seed: int,
    seed_dir: Path,
    train_meetings: list[Meeting],
    train_labels: dict[str, int],
    val_meetings: list[Meeting],
    val_labels: dict[str, int],
    val_gold: dict[str, str],
) -> tuple[int, dict[str, dict], int]:
    """Train one classifier; returns (selected epoch, its dev records, truncated train inputs)."""
    settings = cfg.train
    # one seed for everything random : head initialisation , dropout and the train batches
    set_seed(seed)
    model, tokenizer = load_model_and_tokenizer(cfg.model.name_or_path)
    # same gradients as without ; only active in training mode
    if settings.grad_checkpointing:
        model.gradient_checkpointing_enable()
    # on its device before the optimizer is built : fused AdamW needs the parameters on the GPU
    if torch.cuda.is_available():
        model.to(torch.device("cuda"))
    else:
        model.to(torch.device("cpu"))

    markers = (settings.markers[0], settings.markers[1])
    train_loader = build_dataloader(
        train_meetings, train_labels, tokenizer, settings.past_k, settings.future_k,
        batch_size=settings.batch_size, chunk_batches=settings.chunk_batches, shuffle=True,
        max_length=settings.max_length, separator=settings.separator, markers=markers, seed=seed,
        speaker_tags=settings.speaker_tags,
    )
    val_loader = build_dataloader(
        val_meetings, val_labels, tokenizer, settings.past_k, settings.future_k,
        batch_size=settings.batch_size, chunk_batches=settings.chunk_batches, shuffle=False,
        max_length=settings.max_length, separator=settings.separator, markers=markers,
        speaker_tags=settings.speaker_tags,
    )
    collator = train_loader.collate_fn

    optimizer = build_optimizer(model, settings.lr, settings.weight_decay, fused=settings.fused_optimizer)
    scheduler = build_scheduler(optimizer, train_loader, settings.epochs, settings.warmup_ratio, settings.grad_accum_steps)

    total_steps = settings.epochs * math.ceil(len(train_loader) / settings.grad_accum_steps)
    print(f"[{seed_dir.name}] seed {seed}: {len(train_loader)} train batches per epoch , "
          f"{total_steps} optimizer steps | fp16 {settings.fp16} | fused AdamW {settings.fused_optimizer} | "
          f"grad checkpointing {settings.grad_checkpointing} | speaker tags {settings.speaker_tags}",
          flush=True)

    # every history line is printed and appended to history.jsonl as soon as train creates it
    seed_dir.mkdir(parents=True)
    history_file = open(seed_dir / "history.jsonl", "x", encoding="utf-8")

    def on_log(line: dict) -> None:
        """Append one history line to history.jsonl and print it."""
        history_file.write(json.dumps(line) + "\n")
        history_file.flush()
        if line["type"] == "step":
            text = (f"  step {line['step']}/{total_steps} (epoch {line['epoch']}) | loss {line['train_loss']:.4f} "
                    f"| lr {line['lr']:.2e} | grad_norm {line['grad_norm']:.2f} | ")
            if line["loss_scale"] is not None:
                text = text + f"loss scale {line['loss_scale']:.0f} | "
            print(text + f"{line['seconds'] / 60:.1f} min", flush=True)
        else:
            parts: list[str] = []
            for label in line["per_class_f1"]:
                parts.append(f"{label} {line['per_class_f1'][label]:.3f}")
            print(f"EPOCH {line['epoch']} | train_loss {line['train_loss']:.4f} | val F1 yes {line['val_macro_f1']:.4f} "
                  f"| best {line['is_best']} | {line['seconds'] / 60:.1f} min\n"
                  f"  per-class F1: {' '.join(parts)}", flush=True)

    try:
        selected_epoch, best_records, history = train(
            model, train_loader, val_loader, val_gold, optimizer, scheduler,
            settings.epochs, settings.grad_accum_steps, settings.max_grad_norm, settings.log_every,
            on_log=on_log, fp16=settings.fp16,
        )
    finally:
        history_file.close()

    print(f"[{seed_dir.name}] selected epoch {selected_epoch} , truncated train inputs = {collator.n_truncated}",
          flush=True)
    n_truncated = collator.n_truncated

    # free the GPU before the next model
    del model, optimizer, scheduler, train_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected_epoch, best_records, n_truncated


def run_one_seed(cfg: SelectorConfig, seed: int, run_dir: Path) -> None:
    """train_one_seed, then write predictions.jsonl (predictions.write_predictions) and train_info.json."""
    raise NotImplementedError


def main() -> None:
    """Parse --config, check a clean git tree (runs.git_info / check_clean_tree), create the run folder
    (runs/selector/<run_id>, run_id as runs.make_pred_run_id), then run_one_seed for every seed."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
