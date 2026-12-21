"""Tests for the hierarchical selector model and training loop, with a tiny random encoder on the CPU.

No download: the encoder is a 2-layer DeBERTa-v2 built from a config, and token IDs are made up.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the selector extra: uv sync --extra selector")
pytest.importorskip("smi", reason="needs the selector extra: uv sync --extra selector")

from transformers import DebertaV2Config, DebertaV2Model  # noqa: E402

from agentda.selector.config import load_selector_config  # noqa: E402
from agentda.selector.data import MeetingExample  # noqa: E402
from agentda.selector.model import HierarchicalSelector, new_parameter_lrs, trainable_state  # noqa: E402
from agentda.selector.train import predict_meeting, train_selector  # noqa: E402

BASE = Path(__file__).parent.parent / "configs" / "base" / "selector_b.yaml"

PAD = 0


def tiny_config(sequence_layers: int = 1, freeze: bool = False, chunk_size: int = 4):
    """The base config with a tiny model and a short CPU run."""
    cfg = load_selector_config(BASE)
    cfg.model.sequence_layers = sequence_layers
    cfg.model.heads = 2
    cfg.model.ff_dim = 32
    cfg.model.freeze_encoder = freeze
    cfg.train.chunk_size = chunk_size
    cfg.train.epochs = 2
    cfg.train.fp16 = False
    cfg.train.log_every = 1
    return cfg


def tiny_model(cfg) -> HierarchicalSelector:
    """A 2-layer, 16-dim DeBERTa-v2 encoder with random weights under the selector layers."""
    torch.manual_seed(0)
    encoder_cfg = DebertaV2Config(
        vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, pad_token_id=PAD,
    )
    return HierarchicalSelector(DebertaV2Model(encoder_cfg), cfg.model)


def toy_example(meeting_id: str, n: int) -> MeetingExample:
    """A made-up meeting of ``n`` utterances, every third one evidence, 2 speakers taking turns."""
    utt_ids: list[str] = []
    texts: list[str] = []
    speakers: list[int] = []
    same: list[int] = []
    labels: list[int] = []
    token_ids: list[list[int]] = []
    for i in range(n):
        utt_ids.append(f"{meeting_id}.{i}")
        texts.append("x")
        speakers.append(i % 2)
        same.append(0)
        labels.append(1 if i % 3 == 0 else 0)
        tokens = [1]
        for j in range(1 + i % 4):  # utterances of different lengths, so padding is exercised
            tokens.append(5 + (i + j) % 40)
        tokens.append(2)
        token_ids.append(tokens)
    return MeetingExample(meeting_id, utt_ids, texts, speakers, same, labels, [], token_ids)


def test_forward_gives_one_logit_per_utterance() -> None:
    cfg = tiny_config()
    model = tiny_model(cfg)
    vectors = torch.randn(1, 5, 16)
    speakers = torch.tensor([[0, 1, 0, 1, 0]])
    same = torch.zeros(1, 5, dtype=torch.long)
    mask = torch.ones(1, 5, dtype=torch.bool)
    assert model(vectors, speakers, same, mask).shape == (1, 5)


def test_mean_pool_ignores_padding() -> None:
    # the same utterance padded to a longer batch must get the same vector
    cfg = tiny_config()
    model = tiny_model(cfg)
    model.eval()
    short = model.encode(torch.tensor([[1, 7, 2]]), torch.tensor([[1, 1, 1]]))
    padded = model.encode(torch.tensor([[1, 7, 2, PAD, PAD]]), torch.tensor([[1, 1, 1, 0, 0]]))
    assert torch.allclose(short, padded, atol=1e-5)


def test_no_sequence_layer_scores_each_utterance_alone() -> None:
    # ablation: with 0 layers, changing one utterance's vector must not change another's logit
    cfg = tiny_config(sequence_layers=0)
    model = tiny_model(cfg)
    model.eval()
    assert "sequence." not in new_parameter_lrs(model, 1e-4)
    vectors = torch.randn(1, 3, 16)
    speakers = torch.zeros(1, 3, dtype=torch.long)
    same = torch.zeros(1, 3, dtype=torch.long)
    mask = torch.ones(1, 3, dtype=torch.bool)
    before = model(vectors, speakers, same, mask)
    vectors[0, 2] += 1.0
    after = model(vectors, speakers, same, mask)
    assert torch.allclose(before[0, :2], after[0, :2])


def test_frozen_encoder_is_left_out_of_the_checkpoint() -> None:
    cfg = tiny_config(freeze=True)
    model = tiny_model(cfg)
    state = trainable_state(model, include_encoder=False)
    for name in state:
        assert not name.startswith("encoder.")
    assert "head.weight" in state


def test_predict_scores_every_utterance() -> None:
    cfg = tiny_config(chunk_size=4)
    model = tiny_model(cfg)
    scores = predict_meeting(model, toy_example("M", 10), cfg, PAD, torch.device("cpu"))
    assert len(scores) == 10
    for score in scores:
        assert 0.0 < score < 1.0


@pytest.mark.parametrize("freeze", [False, True])
def test_train_runs_and_saves_the_best_epoch(freeze: bool) -> None:
    cfg = tiny_config(freeze=freeze)
    model = tiny_model(cfg)
    train = [toy_example("A", 9), toy_example("B", 7)]
    val = [toy_example("V", 6)]
    logs: list[dict] = []
    saved: list[dict] = []
    best_epoch, val_scores = train_selector(
        model, train, val, cfg, PAD, torch.device("cpu"), 2.0, logs.append, saved.append
    )
    assert best_epoch in (0, 1)
    assert len(saved) >= 1
    assert len(val_scores["V"]) == 6
    epochs: list[dict] = []
    for line in logs:
        if line["event"] == "epoch":
            epochs.append(line)
    assert len(epochs) == 2
