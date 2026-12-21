"""Design B: the hierarchical selector.

    each utterance alone -> encoder -> one vector u_i (mean or [CLS] pool)
    x_i = LayerNorm(u_i + E_speaker[s_i] + E_same[f_i] + P[position in chunk])
    h   = sequence Transformer over the chunk (every utterance attends to every other one)
    z_i = w . h_i + b ; score_i = sigmoid(z_i)

Parameter names start with ``encoder.`` (pretrained) or one of ``NEW_PREFIXES`` (trained from scratch),
so the optimizer can give the two parts different LRs.
"""

import math

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from agentda.selector.config import SelectorModelConfig

NEW_PREFIXES: tuple[str, ...] = ("speaker.", "same.", "input_norm.", "sequence.", "head.")


def sinusoidal_positions(n: int, dim: int, device: torch.device) -> torch.Tensor:
    """Fixed sinusoidal encoding of positions ``0 .. n - 1``: shape ``(n, dim)`` (works for any chunk length)."""
    position = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(n, dim, device=device)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table


class HierarchicalSelector(nn.Module):
    """Utterance encoder + sequence layer + per-utterance logit."""

    def __init__(self, encoder: PreTrainedModel, cfg: SelectorModelConfig) -> None:
        super().__init__()
        dim = encoder.config.hidden_size
        self.pool = cfg.pool
        self.encoder = encoder
        self.speaker = nn.Embedding(cfg.max_speakers, dim)
        self.same = nn.Embedding(2, dim)
        nn.init.normal_(self.speaker.weight, std=0.02)
        nn.init.normal_(self.same.weight, std=0.02)
        self.input_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.sequence: nn.TransformerEncoder | None = None
        if cfg.sequence_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=cfg.heads,
                dim_feedforward=cfg.ff_dim,
                dropout=cfg.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.sequence = nn.TransformerEncoder(layer, cfg.sequence_layers, enable_nested_tensor=False)
        self.head = nn.Linear(dim, 1)
        if cfg.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Utterance vectors: ``(n, tokens)`` token IDs -> ``(n, dim)``, each utterance encoded alone."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pool == "cls":
            return hidden[:, 0]
        weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

    def forward(
        self, vectors: torch.Tensor, speakers: torch.Tensor, same: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Logits ``(batch, n)`` for chunks of utterance vectors ``(batch, n, dim)``.

        ``speakers`` and ``same`` are ``(batch, n)`` integer tensors; ``mask`` is ``(batch, n)``, True at real utterances.
        """
        n = vectors.shape[1]
        positions = sinusoidal_positions(n, vectors.shape[2], vectors.device).to(vectors.dtype)
        x = vectors + self.speaker(speakers) + self.same(same) + positions.unsqueeze(0)
        x = self.dropout(self.input_norm(x))
        if self.sequence is not None:
            x = self.sequence(x, src_key_padding_mask=~mask)
        return self.head(x).squeeze(-1)


def build_model(cfg: SelectorModelConfig) -> tuple[HierarchicalSelector, PreTrainedTokenizerBase]:
    """Load the pretrained encoder (fp32) and tokenizer, and put the new layers on top."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder)
    encoder = AutoModel.from_pretrained(cfg.encoder, dtype=torch.float32)
    if cfg.grad_checkpointing and not cfg.freeze_encoder:
        encoder.gradient_checkpointing_enable()
    return HierarchicalSelector(encoder, cfg), tokenizer


def new_parameter_lrs(model: nn.Module, lr: float) -> dict[str, float]:
    """``{prefix: lr}`` for each of ``NEW_PREFIXES`` that has trainable parameters (``sequence.`` is absent at 0 layers)."""
    present: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        for prefix in NEW_PREFIXES:
            if name.startswith(prefix):
                present[prefix] = lr
    return present


def trainable_state(model: HierarchicalSelector, include_encoder: bool) -> dict[str, torch.Tensor]:
    """The weights to save: everything, or everything but ``encoder.*`` (a frozen encoder is reloaded from the Hub)."""
    state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("encoder.") and not include_encoder:
            continue
        state[name] = tensor.detach().cpu()
    return state
