"""Selector (S1) metrics over a split.

The headline number is utterance recall against the union of gold evidence; everything else explains it:
- precision / recall / F1 at the threshold, and average precision (threshold-free);
- recall by distance: per gold evidence utterance, the number of turns to the nearest other utterance of the
  same item (its group). This stands in for "reply -> its proposal" distance: AMI has no proposal/response roles.
  Buckets: 1, 2, 3-5, 6-10, 11-30, >30, and "alone" for an utterance whose items have no other evidence;
- pair recall: share of groups with 2+ members whose members were all selected;
- recall by position: by decile of the utterance's index in its meeting;
- random floor: expected recall of picking the same number of utterances per meeting at random;
- recall at fixed budgets (top 10 / 20 / 30 % of each meeting by score), next to recall at the threshold.
All numbers are micro: counts are summed over meetings before dividing.
"""

import math
from dataclasses import dataclass

from smi.eval.layer1_metrics import prf_from_sets

DISTANCE_BUCKETS: tuple[str, ...] = ("1", "2", "3-5", "6-10", "11-30", ">30", "alone")
POSITION_BINS = 10


@dataclass
class MeetingScores:
    """One meeting's utterances in order, with gold labels, gold groups and model scores."""

    meeting_id: str
    utt_ids: list[str]
    labels: list[int]
    scores: list[float]
    groups: list[tuple[str, list[str]]]


def select_at(scores: list[float], threshold: float) -> list[int]:
    """1 for every score ``>= threshold``, else 0."""
    selected: list[int] = []
    for score in scores:
        if score >= threshold:
            selected.append(1)
        else:
            selected.append(0)
    return selected


def select_top(scores: list[float], fraction: float) -> list[int]:
    """1 for the ``ceil(fraction * n)`` highest scores, else 0 (a tie goes to the earlier utterance)."""
    k = math.ceil(fraction * len(scores) - 1e-9)
    order: list[tuple[float, int]] = []
    for index, score in enumerate(scores):
        order.append((-score, index))
    order.sort()
    selected: list[int] = []
    for _ in scores:
        selected.append(0)
    for rank in range(k):
        selected[order[rank][1]] = 1
    return selected


def distance_bucket(distance: int | None) -> str:
    """Bucket name of a distance in turns; ``None`` (no other evidence in its items) is ``"alone"``."""
    if distance is None:
        return "alone"
    if distance == 1:
        return "1"
    elif distance == 2:
        return "2"
    elif distance <= 5:
        return "3-5"
    elif distance <= 10:
        return "6-10"
    elif distance <= 30:
        return "11-30"
    return ">30"


def evidence_distances(utt_ids: list[str], groups: list[tuple[str, list[str]]]) -> dict[str, int | None]:
    """Per gold evidence utterance, turns to the nearest other member of any of its groups (``None`` if none)."""
    position: dict[str, int] = {}
    for index, utt_id in enumerate(utt_ids):
        position[utt_id] = index
    distances: dict[str, int | None] = {}
    for _item_type, members in groups:
        for member in members:
            if member not in distances:
                distances[member] = None
            for other in members:
                if other == member:
                    continue
                gap = abs(position[member] - position[other])
                current = distances[member]
                if current is None or gap < current:
                    distances[member] = gap
    return distances


def average_precision(scores: list[float], labels: list[int]) -> float:
    """Average precision: sum over distinct score levels (highest first) of (recall gain) * (precision there).

    Utterances with equal scores enter together, as with a threshold. 0.0 if there is no positive.
    """
    n_pos = 0
    for label in labels:
        n_pos += label
    if n_pos == 0:
        return 0.0
    pairs: list[tuple[float, int]] = []
    for score, label in zip(scores, labels, strict=True):
        pairs.append((-score, label))
    pairs.sort()
    ap = 0.0
    true_pos = 0
    seen = 0
    index = 0
    while index < len(pairs):
        level = pairs[index][0]
        new_true_pos = 0
        while index < len(pairs) and pairs[index][0] == level:
            new_true_pos += pairs[index][1]
            seen += 1
            index += 1
        true_pos += new_true_pos
        ap += (new_true_pos / n_pos) * (true_pos / seen)
    return ap


def _recall_counts() -> dict[str, int]:
    """A fresh ``{"gold", "selected"}`` counter."""
    return {"gold": 0, "selected": 0}


def _with_recall(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Add ``recall = selected / gold`` (0.0 for an empty bucket) to each counter."""
    result: dict[str, dict[str, float]] = {}
    for name, count in counts.items():
        recall = count["selected"] / count["gold"] if count["gold"] else 0.0
        result[name] = {"gold": count["gold"], "selected": count["selected"], "recall": recall}
    return result


def evaluate(meetings: list[MeetingScores], threshold: float, budgets: list[float]) -> dict:
    """All selector metrics for ``meetings`` at ``threshold``, plus recall at each budget fraction."""
    all_scores: list[float] = []
    all_labels: list[int] = []
    predicted: set[str] = set()
    gold: set[str] = set()
    by_distance: dict[str, dict[str, int]] = {}
    for bucket in DISTANCE_BUCKETS:
        by_distance[bucket] = _recall_counts()
    by_position: dict[str, dict[str, int]] = {}
    for decile in range(POSITION_BINS):
        by_position[str(decile)] = _recall_counts()
    n_pair_groups = 0
    n_pairs_kept = 0
    expected_random_hits = 0.0
    budget_hits: dict[str, int] = {}
    for budget in budgets:
        budget_hits[str(budget)] = 0

    for meeting in meetings:
        n = len(meeting.utt_ids)
        selected = select_at(meeting.scores, threshold)
        selected_ids: set[str] = set()
        n_gold = 0
        for index in range(n):
            utt_id = meeting.utt_ids[index]
            all_scores.append(meeting.scores[index])
            all_labels.append(meeting.labels[index])
            if selected[index]:
                predicted.add(utt_id)
                selected_ids.add(utt_id)
            if meeting.labels[index]:
                gold.add(utt_id)
                n_gold += 1
                decile = str(index * POSITION_BINS // n)
                by_position[decile]["gold"] += 1
                by_position[decile]["selected"] += selected[index]

        distances = evidence_distances(meeting.utt_ids, meeting.groups)
        for utt_id, distance in distances.items():
            bucket = distance_bucket(distance)
            by_distance[bucket]["gold"] += 1
            if utt_id in selected_ids:
                by_distance[bucket]["selected"] += 1

        for _item_type, members in meeting.groups:
            if len(members) < 2:
                continue
            n_pair_groups += 1
            all_kept = True
            for member in members:
                if member not in selected_ids:
                    all_kept = False
            if all_kept:
                n_pairs_kept += 1

        n_selected = 0
        for flag in selected:
            n_selected += flag
        expected_random_hits += n_gold * n_selected / n  # each gold utterance is picked with chance n_selected / n

        for budget in budgets:
            top = select_top(meeting.scores, budget)
            for index in range(n):
                if top[index] and meeting.labels[index]:
                    budget_hits[str(budget)] += 1

    overall = prf_from_sets(predicted, gold)
    n_utterances = len(all_labels)
    recall_at_budget: dict[str, float] = {}
    for budget in budgets:
        recall_at_budget[str(budget)] = budget_hits[str(budget)] / len(gold) if gold else 0.0
    return {
        "threshold": threshold,
        "n_meetings": len(meetings),
        "n_utterances": n_utterances,
        "n_gold": len(gold),
        "n_selected": len(predicted),
        "selected_fraction": len(predicted) / n_utterances if n_utterances else 0.0,
        "p": overall["p"],
        "r": overall["r"],
        "f1": overall["f1"],
        "average_precision": average_precision(all_scores, all_labels),
        "random_floor_r": expected_random_hits / len(gold) if gold else 0.0,
        "pair_recall": n_pairs_kept / n_pair_groups if n_pair_groups else 0.0,
        "n_pair_groups": n_pair_groups,
        "recall_by_distance": _with_recall(by_distance),
        "recall_by_position": _with_recall(by_position),
        "recall_at_budget": recall_at_budget,
    }
