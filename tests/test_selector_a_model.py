"""Tests for selector_a metrics, loss, optimizer and the training loop (tiny DeBERTa, CPU, no download)."""

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_selector_a_data import FakeTokenizer  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification  # noqa: E402

from agentda.selector_a.collator import WindowCollator  # noqa: E402
from agentda.selector_a.config import TrainConfig  # noqa: E402
from agentda.selector_a.dataset import WindowDataset  # noqa: E402
from agentda.selector_a.metrics import average_precision  # noqa: E402
from agentda.selector_a.model import build_optimizer, predict, selector_loss  # noqa: E402
from agentda.selector_a.sampler import LengthBucketBatchSampler  # noqa: E402
from agentda.selector_a.train import positive_weight, train  # noqa: E402

TOY_ROOT = Path(__file__).parent / "fixtures" / "toy"


def tiny_model() -> DebertaV2ForSequenceClassification:
    """A 1-layer DeBERTa-v2 with random weights and a 1-output head."""
    config = DebertaV2Config(
        vocab_size=500, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=128, num_labels=1,
    )
    torch.manual_seed(0)
    return DebertaV2ForSequenceClassification(config)


def toy_loader(dataset: WindowDataset, shuffle: bool) -> DataLoader:
    """The toy meeting in batches of 4, through the fake tokenizer."""
    lengths: list[int] = []
    for _item in dataset.items:
        lengths.append(1)
    sampler = LengthBucketBatchSampler(lengths, batch_size=4, chunk_batches=1, shuffle=shuffle)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=WindowCollator(FakeTokenizer(), 128))


def test_average_precision() -> None:
    # Ranking: 0.9 (pos), 0.8, 0.7 (pos), 0.6. Precision at the positives: 1/1 and 2/3 -> AP = (1 + 2/3) / 2.
    assert average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0]) == pytest.approx(5 / 6)
    # A tie is one level: both taken together -> 1 positive of 2 seen -> AP = 1 * 1/2.
    assert average_precision([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        average_precision([0.5], [0])


def test_selector_loss() -> None:
    logits = torch.tensor([0.0, 0.0])
    labels = torch.tensor([1.0, 0.0])
    # sigmoid(0) = 0.5. Positive: 3 * -ln(0.5) = 3 ln 2; negative: -ln(0.5) = ln 2 -> mean = 2 ln 2.
    assert selector_loss(logits, labels, pos_weight=3.0).item() == pytest.approx(2 * math.log(2))
    # Focal, gamma 2: p_t = 0.5 for both -> each term x (1 - 0.5)^2 = 0.25 -> 0.5 ln 2.
    focal = selector_loss(logits, labels, pos_weight=3.0, loss="focal", gamma=2.0)
    assert focal.item() == pytest.approx(0.5 * math.log(2))


def test_build_optimizer_decay_groups() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.LayerNorm(2))
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.01)
    decay, no_decay = optimizer.param_groups
    assert len(decay["params"]) == 1  # the 2 x 3 weight matrix
    assert len(no_decay["params"]) == 3  # linear bias, LayerNorm weight and bias
    assert decay["weight_decay"] == 0.01
    assert no_decay["weight_decay"] == 0.0


def test_positive_weight_toy() -> None:
    # Toy labels [0, 1, 1, 1, 0, 0, 0, 1, 1, 0]: 5 negatives / 5 positives.
    assert positive_weight(WindowDataset(TOY_ROOT, ["TOY01a"], k=1, strip_markers=True)) == 1.0


def test_train_and_predict_tiny() -> None:
    dataset = WindowDataset(TOY_ROOT, ["TOY01a"], k=1, strip_markers=True)
    cfg = TrainConfig(
        epochs=2, batch_size=4, chunk_batches=1, lr=1e-3, weight_decay=0.01, warmup_ratio=0.1, max_grad_norm=1.0,
        fp16=False, loss="bce", focal_gamma=2.0, log_every=1, seed=0,
    )
    model = tiny_model()
    lines: list[dict] = []
    best = train(model, toy_loader(dataset, True), toy_loader(dataset, False), cfg, 1.0, lines.append)

    epochs: list[dict] = []
    for line in lines:
        if line["type"] == "epoch":
            epochs.append(line)
    assert len(epochs) == 2
    assert best["best_epoch"] in (1, 2)
    assert set(best["state"]) == set(model.state_dict())
    assert len(best["dev_scores"]) == 10
    for score in best["dev_scores"].values():
        assert 0.0 < score < 1.0

    model.load_state_dict(best["state"])  # the saved best epoch reproduces its dev scores
    again = predict(model, toy_loader(dataset, False))
    for utt_id, score in best["dev_scores"].items():
        assert again[utt_id] == pytest.approx(score, abs=1e-6)
