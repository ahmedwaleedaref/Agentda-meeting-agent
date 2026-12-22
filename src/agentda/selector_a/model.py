"""The Design A model: a pretrained encoder with a 1-output head on h[CLS], its loss, optimizer and scheduler.

score = sigmoid(logit) = P(this utterance is evidence). The loss is computed here, never by the HF model.
"""

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_scheduler,
)


def load_model(name_or_path: str, grad_checkpointing: bool = False) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Encoder + a new, randomly initialised 768 x 1 head (HF warns about the new head: expected).

    ``name_or_path``: a Hub name (``microsoft/deberta-v3-base``) or a saved run's ``model/`` folder.
    """
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1, dtype=torch.float32)
    if grad_checkpointing:
        model.gradient_checkpointing_enable()
    return model, tokenizer


def selector_loss(
    logits: torch.Tensor, labels: torch.Tensor, pos_weight: float, loss: str = "bce", gamma: float = 2.0
) -> torch.Tensor:
    """Mean weighted BCE; ``loss="focal"`` also multiplies each term by ``(1 - p_t) ** gamma``.

    ``pos_weight`` multiplies the loss of positives (about 28: one evidence utterance per 28 others).
    Focal: ``p_t`` is the probability given to the true class, so easy, confident examples count less.
    """
    weight = torch.tensor(pos_weight, device=logits.device)
    terms = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight, reduction="none")
    if loss == "focal":
        p = torch.sigmoid(logits)
        p_t = p * labels + (1 - p) * (1 - labels)
        terms = (1 - p_t) ** gamma * terms
    return terms.mean()


def build_optimizer(model: PreTrainedModel, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW; weight decay on 2-D weights only (not biases or LayerNorm). Fused on GPU (move the model first)."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=lr, fused=True if fused else None)


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float) -> LRScheduler:
    """Linear warmup from 0 to lr over ``warmup_ratio`` of the steps, then linear decay to 0."""
    return get_scheduler(
        "linear", optimizer, num_warmup_steps=int(warmup_ratio * total_steps), num_training_steps=total_steps
    )


def predict(model: PreTrainedModel, loader: DataLoader, fp16: bool = False) -> dict[str, float]:
    """``{utt_id: score}`` for every window in ``loader``; sigmoid in fp32. Sets ``model.eval()``."""
    model.eval()
    device = next(model.parameters()).device
    scores: dict[str, float] = {}
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(
                    input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)
                ).logits
            probabilities = torch.sigmoid(logits.float().squeeze(-1)).tolist()
            for utt_id, probability in zip(batch["utt_ids"], probabilities, strict=True):
                scores[utt_id] = probability
    return scores
