"""Train and run the hierarchical selector.

One batch = one chunk of one meeting. With a fine-tuned encoder, the chunk's utterances go through the encoder
with gradient; with a frozen encoder, every meeting's utterance vectors are computed once (no gradient) and
only the layers above are trained.

Loss: binary cross-entropy on every real utterance of the chunk, positives weighted by ``pos_weight``
(or focal loss), averaged over the chunk's utterances. The best epoch is the one with the highest val average
precision; the threshold is picked afterwards from the val scores (``threshold.pick_threshold``).
"""

import random
import time
from collections.abc import Callable

import torch
from torch.nn import functional

from smi.models.model import build_optimizer, build_scheduler

from agentda.selector.chunks import central_chunk, inference_chunks, train_chunks
from agentda.selector.config import SelectorRunConfig
from agentda.selector.data import MeetingExample
from agentda.selector.metrics import average_precision
from agentda.selector.model import HierarchicalSelector, new_parameter_lrs, trainable_state


def pad_tokens(token_lists: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token lists to the longest one: ``(input_ids, attention_mask)``, both ``(n, longest)``."""
    longest = 0
    for tokens in token_lists:
        longest = max(longest, len(tokens))
    input_ids = torch.full((len(token_lists), longest), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(token_lists), longest), dtype=torch.long)
    for row, tokens in enumerate(token_lists):
        input_ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        attention_mask[row, : len(tokens)] = 1
    return input_ids.to(device), attention_mask.to(device)


def encode_span(
    model: HierarchicalSelector, example: MeetingExample, start: int, end: int, pad_id: int, device: torch.device
) -> torch.Tensor:
    """Vectors ``(end - start, dim)`` of utterances ``start .. end - 1`` in one encoder call (keeps the gradient)."""
    input_ids, attention_mask = pad_tokens(example.token_ids[start:end], pad_id, device)
    return model.encode(input_ids, attention_mask)


@torch.no_grad()
def encode_meeting(
    model: HierarchicalSelector, example: MeetingExample, pad_id: int, device: torch.device, batch: int, fp16: bool
) -> torch.Tensor:
    """Vectors ``(n, dim)`` of all utterances of a meeting, ``batch`` utterances per encoder call, no gradient."""
    parts: list[torch.Tensor] = []
    for start in range(0, len(example.token_ids), batch):
        end = min(start + batch, len(example.token_ids))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            vectors = encode_span(model, example, start, end, pad_id, device)
        parts.append(vectors.float())
    return torch.cat(parts)


def feature_tensors(
    example: MeetingExample, start: int, end: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(speakers, same, mask)`` of one chunk, each ``(1, end - start)``."""
    speakers = torch.tensor([example.speakers[start:end]], dtype=torch.long, device=device)
    same = torch.tensor([example.same[start:end]], dtype=torch.long, device=device)
    mask = torch.ones((1, end - start), dtype=torch.bool, device=device)
    return speakers, same, mask


def selector_loss(
    logits: torch.Tensor, labels: torch.Tensor, pos_weight: float, loss_name: str, gamma: float
) -> torch.Tensor:
    """Mean over the chunk's utterances of weighted BCE, or of focal loss (BCE times ``(1 - p_true) ** gamma``)."""
    logits = logits.float()
    weight = torch.tensor(pos_weight, device=logits.device)
    per_utterance = functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight, reduction="none")
    if loss_name == "focal":
        probability = torch.sigmoid(logits)
        p_true = torch.where(labels == 1, probability, 1 - probability)
        per_utterance = per_utterance * (1 - p_true) ** gamma
    return per_utterance.mean()


@torch.no_grad()
def predict_meeting(
    model: HierarchicalSelector,
    example: MeetingExample,
    cfg: SelectorRunConfig,
    pad_id: int,
    device: torch.device,
    vectors: torch.Tensor | None = None,
) -> list[float]:
    """Score every utterance of a meeting: overlapping chunks, each utterance scored in its most central chunk."""
    was_training = model.training
    model.eval()
    fp16 = cfg.train.fp16 and device.type == "cuda"
    if vectors is None:
        vectors = encode_meeting(model, example, pad_id, device, cfg.train.encode_batch, fp16)
    n = len(example.utt_ids)
    chunks = inference_chunks(n, cfg.train.chunk_size)
    assignment = central_chunk(n, chunks)
    scores: list[float] = []
    for _ in range(n):
        scores.append(0.0)
    for chunk_index, (start, end) in enumerate(chunks):
        speakers, same, mask = feature_tensors(example, start, end, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits = model(vectors[start:end].unsqueeze(0), speakers, same, mask)
        probabilities = torch.sigmoid(logits.float())[0].tolist()
        for offset, probability in enumerate(probabilities):
            if assignment[start + offset] == chunk_index:
                scores[start + offset] = probability
    if was_training:
        model.train()
    return scores


def predict_examples(
    model: HierarchicalSelector,
    examples: list[MeetingExample],
    cfg: SelectorRunConfig,
    pad_id: int,
    device: torch.device,
    cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, list[float]]:
    """``meeting_id -> scores`` for every example (``cache`` holds frozen-encoder vectors, if any)."""
    scores_by_meeting: dict[str, list[float]] = {}
    for example in examples:
        vectors = None
        if cache is not None:
            vectors = cache[example.meeting_id]
        scores_by_meeting[example.meeting_id] = predict_meeting(model, example, cfg, pad_id, device, vectors)
    return scores_by_meeting


def val_average_precision(examples: list[MeetingExample], scores_by_meeting: dict[str, list[float]]) -> float:
    """Average precision over all val utterances together."""
    all_scores: list[float] = []
    all_labels: list[int] = []
    for example in examples:
        all_scores.extend(scores_by_meeting[example.meeting_id])
        all_labels.extend(example.labels)
    return average_precision(all_scores, all_labels)


def epoch_plan(examples: list[MeetingExample], chunk_size: int, rng: random.Random) -> list[tuple[int, int, int]]:
    """One epoch's batches as ``(example index, start, end)``: a random start offset per epoch, chunks shuffled."""
    offset = 0
    if chunk_size > 0:
        offset = rng.randrange(chunk_size)
    plan: list[tuple[int, int, int]] = []
    for example_index, example in enumerate(examples):
        for start, end in train_chunks(len(example.utt_ids), chunk_size, offset):
            plan.append((example_index, start, end))
    rng.shuffle(plan)
    return plan


def train_selector(
    model: HierarchicalSelector,
    train_examples: list[MeetingExample],
    val_examples: list[MeetingExample],
    cfg: SelectorRunConfig,
    pad_id: int,
    device: torch.device,
    pos_weight: float,
    on_log: Callable[[dict], None],
    on_best: Callable[[dict[str, torch.Tensor]], None],
) -> tuple[int, dict[str, list[float]]]:
    """Train for ``cfg.train.epochs``; after each epoch score the val split and call ``on_best`` with the weights
    when val average precision improves (a tie keeps the earlier epoch). Returns ``(best epoch, its val scores)``."""
    train_cfg = cfg.train
    fp16 = train_cfg.fp16 and device.type == "cuda"
    frozen = cfg.model.freeze_encoder
    model.to(device)

    train_cache: dict[str, torch.Tensor] | None = None
    val_cache: dict[str, torch.Tensor] | None = None
    if frozen:
        model.encoder.eval()  # no dropout in a frozen encoder
        train_cache = {}
        for example in train_examples:
            train_cache[example.meeting_id] = encode_meeting(model, example, pad_id, device, train_cfg.encode_batch, fp16)
        val_cache = {}
        for example in val_examples:
            val_cache[example.meeting_id] = encode_meeting(model, example, pad_id, device, train_cfg.encode_batch, fp16)
        on_log({"event": "encoded", "train_meetings": len(train_cache), "val_meetings": len(val_cache)})

    rng = random.Random(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    plans: list[list[tuple[int, int, int]]] = []
    for _ in range(train_cfg.epochs):
        plans.append(epoch_plan(train_examples, train_cfg.chunk_size, rng))
    longest_plan = plans[0]
    for plan in plans:
        if len(plan) > len(longest_plan):
            longest_plan = plan

    group_lrs = new_parameter_lrs(model, train_cfg.new_lr)
    optimizer = build_optimizer(
        model, train_cfg.encoder_lr, train_cfg.weight_decay, fused=device.type == "cuda", group_lrs=group_lrs
    )
    # the schedule is counted on the longest epoch (epochs differ by at most one chunk per meeting)
    scheduler = build_scheduler(optimizer, longest_plan, train_cfg.epochs, train_cfg.warmup_ratio, train_cfg.grad_accum_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)

    best_epoch = -1
    best_ap = -1.0
    best_scores: dict[str, list[float]] = {}
    step = 0
    for epoch in range(train_cfg.epochs):
        model.train()
        if frozen:
            model.encoder.eval()
        started = time.time()
        running_loss = 0.0
        running_count = 0
        plan = plans[epoch]
        for batch_number, (example_index, start, end) in enumerate(plan):
            example = train_examples[example_index]
            speakers, same, mask = feature_tensors(example, start, end, device)
            labels = torch.tensor([example.labels[start:end]], dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                if train_cache is not None:
                    vectors = train_cache[example.meeting_id][start:end]
                else:
                    vectors = encode_span(model, example, start, end, pad_id, device)
                logits = model(vectors.unsqueeze(0), speakers, same, mask)
            loss = selector_loss(logits, labels, pos_weight, train_cfg.loss, train_cfg.focal_gamma)
            scaler.scale(loss / train_cfg.grad_accum_steps).backward()
            running_loss += loss.item()
            running_count += 1

            last_of_group = (batch_number + 1) % train_cfg.grad_accum_steps == 0 or batch_number + 1 == len(plan)
            if last_of_group:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                if step % train_cfg.log_every == 0:
                    on_log({
                        "event": "train",
                        "epoch": epoch,
                        "step": step,
                        "loss": running_loss / running_count,
                        "lr_encoder": scheduler.get_last_lr()[0],
                    })
                    running_loss = 0.0
                    running_count = 0

        val_scores = predict_examples(model, val_examples, cfg, pad_id, device, val_cache)
        val_ap = val_average_precision(val_examples, val_scores)
        improved = val_ap > best_ap
        on_log({
            "event": "epoch",
            "epoch": epoch,
            "steps": step,
            "val_average_precision": val_ap,
            "best": improved,
            "seconds": round(time.time() - started, 1),
        })
        if improved:
            best_ap = val_ap
            best_epoch = epoch
            best_scores = val_scores
            on_best(trainable_state(model, include_encoder=not frozen))
    return best_epoch, best_scores
