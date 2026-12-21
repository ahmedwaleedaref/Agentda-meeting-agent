"""Pick the selector threshold for recall, on dev."""

import math


def _descending(value: float) -> float:
    """Sort key for a descending sort."""
    return -value


def pick_threshold(scores: list[float], labels: list[int], target_recall: float) -> float:
    """The highest threshold ``t`` such that selecting ``score >= t`` reaches ``target_recall`` on these labels.

    With ``P`` positives sorted by score (highest first), ``t`` is the score of positive number
    ``ceil(target_recall * P)``. Ties at ``t`` are selected too, so recall can only be higher.
    Raises ``ValueError`` if there is no positive or ``target_recall`` is not in ``(0, 1]``.
    """
    if target_recall <= 0 or target_recall > 1:
        raise ValueError(f"target_recall must be in (0, 1], got {target_recall}")
    positive_scores: list[float] = []
    for score, label in zip(scores, labels, strict=True):
        if label == 1:
            positive_scores.append(score)
    if not positive_scores:
        raise ValueError("no positive labels: the threshold is undefined")
    positive_scores.sort(key=_descending)
    needed = math.ceil(target_recall * len(positive_scores) - 1e-9)  # 1e-9: 0.9 * 10 is 9.000000000000002
    return positive_scores[needed - 1]
