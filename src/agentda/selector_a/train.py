"""Fine-tune the selector on train, score dev after every epoch, keep the epoch with the best dev average precision."""

import time
from collections.abc import Callable

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentda.selector_a.collator import WindowCollator
from agentda.selector_a.config import SelectorConfig, TrainConfig
from agentda.selector_a.dataset import WindowDataset
from agentda.selector_a.metrics import average_precision
from agentda.selector_a.model import build_optimizer, build_scheduler, predict, selector_loss
from agentda.selector_a.sampler import LengthBucketBatchSampler, char_length


def make_loader(
    dataset: WindowDataset, tokenizer: PreTrainedTokenizerBase, cfg: SelectorConfig, shuffle: bool
) -> DataLoader:
    """dataset -> length-bucket batches -> collator. ``shuffle`` for train, longest first for eval."""
    lengths: list[int] = []
    for item in dataset.items:
        lengths.append(char_length(item))
    sampler = LengthBucketBatchSampler(
        lengths, cfg.train.batch_size, cfg.train.chunk_batches, shuffle, seed=cfg.train.seed
    )
    collator = WindowCollator(tokenizer, cfg.window.max_tokens)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, pin_memory=torch.cuda.is_available())


def positive_weight(dataset: WindowDataset) -> float:
    """Negatives / positives: the loss weight that makes both classes count about equally."""
    n_pos = 0
    for item in dataset.items:
        n_pos += item.label
    if n_pos == 0:
        raise ValueError("no positive labels in the training data")
    return (len(dataset) - n_pos) / n_pos


def split_ap(scores: dict[str, float], dataset: WindowDataset) -> float:
    """Average precision of ``scores`` against the labels of ``dataset``."""
    score_list: list[float] = []
    labels: list[int] = []
    for item in dataset.items:
        score_list.append(scores[item.utt_id])
        labels.append(item.label)
    return average_precision(score_list, labels)


def train(
    model: PreTrainedModel,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    cfg: TrainConfig,
    pos_weight: float,
    on_log: Callable[[dict], None],
) -> dict:
    """Train ``cfg.epochs`` epochs; ``on_log`` gets every history line as it is made.

    Returns ``{"best_epoch", "best_dev_ap", "dev_scores", "state"}``: dev scores and weights (on CPU) of the best
    epoch. A tie keeps the earlier epoch. Each step: forward (fp16 autocast if ``cfg.fp16``), weighted loss,
    backward through the scaled loss, unscale, clip the gradient norm, optimizer step, scheduler step.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.fp16 and device.type != "cuda":
        raise ValueError("fp16 needs a GPU; set train.fp16 to false on CPU")
    model.to(device)  # before the optimizer: fused AdamW needs the parameters on the GPU
    optimizer = build_optimizer(model, cfg.lr, cfg.weight_decay)
    scheduler = build_scheduler(optimizer, cfg.epochs * len(train_loader), cfg.warmup_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16)
    best = {"best_epoch": 0, "best_dev_ap": -1.0, "dev_scores": {}, "state": {}}
    step = 0

    for epoch in range(1, cfg.epochs + 1):
        start = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        log_loss = 0.0
        log_batches = 0
        for batch in train_loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.fp16):
                logits = model(
                    input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)
                ).logits
            loss = selector_loss(
                logits.float().squeeze(-1), batch["labels"].to(device), pos_weight, cfg.loss, cfg.focal_gamma
            )
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # true gradients again, so clipping sees their real size
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            lr = scheduler.get_last_lr()[0]
            scaler.step(optimizer)  # skipped if a gradient overflowed in fp16
            scaler.update()
            scheduler.step()
            step += 1
            epoch_loss += loss.item()
            log_loss += loss.item()
            log_batches += 1
            if step % cfg.log_every == 0:
                on_log({
                    "type": "step", "step": step, "epoch": epoch, "train_loss": log_loss / log_batches, "lr": lr,
                    "grad_norm": grad_norm.item(), "seconds": round(time.perf_counter() - start, 1),
                })
                log_loss = 0.0
                log_batches = 0

        dev_scores = predict(model, dev_loader, cfg.fp16)
        dev_ap = split_ap(dev_scores, dev_loader.dataset)
        is_best = dev_ap > best["best_dev_ap"]
        if is_best:
            state: dict[str, torch.Tensor] = {}
            for name, tensor in model.state_dict().items():
                state[name] = tensor.detach().cpu().clone()
            best = {"best_epoch": epoch, "best_dev_ap": dev_ap, "dev_scores": dev_scores, "state": state}
        on_log({
            "type": "epoch", "epoch": epoch, "train_loss": epoch_loss / len(train_loader), "dev_ap": dev_ap,
            "is_best": is_best, "seconds": round(time.perf_counter() - start, 1),
        })
    return best
