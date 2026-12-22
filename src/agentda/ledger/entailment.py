"""Entailment model: does one sentence follow from another?

Runs on the CPU, because llama-server fills the GPU. Its libraries are an optional extra
(``uv sync --extra entailment``) and are imported only when a merge needs them.
"""

from functools import lru_cache
from typing import Any

BATCH_SIZE = 32


@lru_cache(maxsize=1)
def load_model(name: str) -> tuple[Any, Any]:
    """Load ``(tokenizer, model)`` from Hugging Face; the first call downloads the model (1.6 GB)."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("merging duplicates needs the entailment extra: uv sync --extra entailment") from error
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.eval()
    return tokenizer, model


def entailment_labels(pairs: list[tuple[str, str]], model_name: str) -> list[str]:
    """For each ``(premise, hypothesis)``: ``entailment``, ``neutral`` or ``contradiction``.

    The label is the model's highest score, so there is no threshold.
    """
    if not pairs:
        return []
    tokenizer, model = load_model(model_name)
    import torch

    labels: list[str] = []
    for start in range(0, len(pairs), BATCH_SIZE):
        premises: list[str] = []
        hypotheses: list[str] = []
        for premise, hypothesis in pairs[start : start + BATCH_SIZE]:
            premises.append(premise)
            hypotheses.append(hypothesis)
        inputs = tokenizer(premises, hypotheses, padding=True, return_tensors="pt")
        with torch.inference_mode():
            best = model(**inputs).logits.argmax(dim=-1).tolist()
        for index in best:
            labels.append(model.config.id2label[index].lower())
    return labels
