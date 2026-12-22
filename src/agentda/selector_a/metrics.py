"""Selector metrics (pure Python). Same definitions as Design B, so the two designs are comparable.

The headline is utterance recall against the union of gold evidence at a threshold picked on dev; the rest explains
it. All numbers are micro: counts are summed over meetings before dividing.
- P / R / F1 and the selected fraction at the threshold; average precision (threshold-free);
- recall at fixed budgets (top 10 / 20 / 30 % of each meeting) and the random floor at the same selection size;
- recall by distance: turns from a gold evidence utterance to the nearest other utterance of the same item
  (stands in for "reply -> its proposal": AMI has no proposal / response roles); "alone" = no other evidence;
- pair recall: share of items with 2+ evidence utterances whose evidence was all selected;
- recall by position: by decile of the utterance's place in its meeting;
- extras: recall on "suggest" dialogue acts (sug, el.sug) and on short turns (<= 3 words), the replies and
  proposals the design document warns are easy to lose. Dialogue-act labels are used here only, never as input.
"""

import math
from dataclasses import dataclass

DISTANCE_BUCKETS: tuple[str, ...] = ("1", "2", "3-5", "6-10", "11-30", ">30", "alone")
SUGGEST_LABELS = ("sug", "el.sug")
SHORT_WORDS = 3


@dataclass
class MeetingScores:
    """One meeting, utterances in transcript order."""

    utt_ids: list[str]
    labels: list[int]  # 1 = evidence for any gold item
    scores: list[float]
    groups: list[list[str]]  # gold evidence per item
    da_labels: list[str]  # AMI dialogue-act label (evaluation only)
    n_words: list[int]


def pick_threshold(scores: list[float], labels: list[int], target_recall: float) -> float:
    """The highest threshold ``t`` whose selection ``score >= t`` reaches ``target_recall``.

    With the P positive scores sorted high to low, ``t`` is positive number ``ceil(target_recall * P)``.
    """
    if not 0 < target_recall <= 1:
        raise ValueError(f"target_recall must be in (0, 1], got {target_recall}")
    positives: list[float] = []
    for score, label in zip(scores, labels, strict=True):
        if label == 1:
            positives.append(score)
    if not positives:
        raise ValueError("no positive labels: the threshold is undefined")
    positives.sort(reverse=True)
    needed = math.ceil(target_recall * len(positives) - 1e-9)  # 1e-9: 0.9 * 10 is 9.000000000000002 in floats
    return positives[needed - 1]


def select_at(scores: list[float], threshold: float) -> list[int]:
    """1 for every score ``>= threshold``, else 0."""
    selected: list[int] = []
    for score in scores:
        selected.append(1 if score >= threshold else 0)
    return selected


def select_top(scores: list[float], fraction: float) -> list[int]:
    """1 for the ``ceil(fraction * n)`` highest scores (a tie goes to the earlier utterance), else 0."""
    ranked: list[tuple[float, int]] = []
    for i, score in enumerate(scores):
        ranked.append((-score, i))
    ranked.sort()
    selected = [0] * len(scores)
    for _neg_score, i in ranked[: math.ceil(fraction * len(scores))]:
        selected[i] = 1
    return selected


def evidence_distances(utt_ids: list[str], groups: list[list[str]]) -> dict[str, int | None]:
    """Per gold evidence utterance: turns to the nearest other member of any of its groups (``None`` if none)."""
    position: dict[str, int] = {}
    for i, utt_id in enumerate(utt_ids):
        position[utt_id] = i
    nearest: dict[str, int | None] = {}
    for group in groups:
        for member in group:
            best = nearest.get(member)
            for other in group:
                if other == member:
                    continue
                gap = abs(position[member] - position[other])
                if best is None or gap < best:
                    best = gap
            nearest[member] = best
    return nearest


def distance_bucket(distance: int | None) -> str:
    """Bucket name of a distance in turns (see ``DISTANCE_BUCKETS``)."""
    if distance is None:
        return "alone"
    if distance < 1:
        raise ValueError(f"distance between two utterances must be >= 1, got {distance}")
    if distance <= 2:
        return str(distance)
    if distance <= 5:
        return "3-5"
    if distance <= 10:
        return "6-10"
    if distance <= 30:
        return "11-30"
    return ">30"


def _recall(gold: int, selected: int) -> dict[str, float]:
    """``{"gold", "selected", "recall"}``; recall 0.0 for an empty bucket."""
    return {"gold": gold, "selected": selected, "recall": selected / gold if gold else 0.0}


def prf(selected: int, gold: int, hits: int) -> tuple[float, float, float]:
    """Precision, recall, F1 from counts (0.0 when a denominator is 0)."""
    p = hits / selected if selected else 0.0
    r = hits / gold if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def evaluate(meetings: list[MeetingScores], threshold: float, budgets: list[float]) -> dict:
    """All selector metrics for ``meetings`` at ``threshold``, plus recall at each budget fraction."""
    n_utt = n_gold = n_selected = n_hits = 0
    random_hits = 0.0
    all_scores: list[float] = []
    all_labels: list[int] = []
    budget_hits: dict[float, int] = {}
    for fraction in budgets:
        budget_hits[fraction] = 0
    by_distance: dict[str, list[int]] = {}
    for bucket in DISTANCE_BUCKETS:
        by_distance[bucket] = [0, 0]  # [gold, selected]
    by_position: dict[str, list[int]] = {}
    for decile in range(10):
        by_position[str(decile)] = [0, 0]
    suggest = [0, 0]
    short = [0, 0]
    pairs = [0, 0]  # [items with 2+ evidence, of them all selected]

    for m in meetings:
        selected = select_at(m.scores, threshold)
        meeting_gold = sum(m.labels)
        n_utt += len(m.labels)
        n_gold += meeting_gold
        n_selected += sum(selected)
        random_hits += meeting_gold * sum(selected) / len(m.labels)  # each positive is kept with prob. s / n
        all_scores.extend(m.scores)
        all_labels.extend(m.labels)
        for fraction in budgets:
            top = select_top(m.scores, fraction)
            for label, keep in zip(m.labels, top, strict=True):
                budget_hits[fraction] += label * keep

        distances = evidence_distances(m.utt_ids, m.groups)
        is_selected: dict[str, int] = {}
        for i in range(len(m.labels)):
            is_selected[m.utt_ids[i]] = selected[i]
            if m.labels[i] == 0:
                continue
            n_hits += selected[i]
            buckets = [by_distance[distance_bucket(distances[m.utt_ids[i]])], by_position[str(10 * i // len(m.labels))]]
            if m.da_labels[i] in SUGGEST_LABELS:
                buckets.append(suggest)
            if m.n_words[i] <= SHORT_WORDS:
                buckets.append(short)
            for bucket in buckets:
                bucket[0] += 1
                bucket[1] += selected[i]
        for group in m.groups:
            if len(group) >= 2:
                pairs[0] += 1
                all_kept = 1
                for utt_id in group:
                    all_kept = min(all_kept, is_selected[utt_id])
                pairs[1] += all_kept

    p, r, f1 = prf(n_selected, n_gold, n_hits)
    r_at_budget: dict[str, float] = {}
    for fraction in budgets:
        r_at_budget[str(fraction)] = budget_hits[fraction] / n_gold if n_gold else 0.0
    distance_table: dict[str, dict[str, float]] = {}
    for bucket, (gold, kept) in by_distance.items():
        distance_table[bucket] = _recall(gold, kept)
    position_table: dict[str, dict[str, float]] = {}
    for decile, (gold, kept) in by_position.items():
        position_table[decile] = _recall(gold, kept)
    return {
        "threshold": threshold,
        "n_meetings": len(meetings),
        "n_utterances": n_utt,
        "n_gold": n_gold,
        "p": p,
        "r": r,
        "f1": f1,
        "selected_fraction": n_selected / n_utt if n_utt else 0.0,
        "average_precision": average_precision(all_scores, all_labels),
        "random_floor_r": random_hits / n_gold if n_gold else 0.0,
        "r_at_budget": r_at_budget,
        "pair_recall": pairs[1] / pairs[0] if pairs[0] else 0.0,
        "recall_suggest": _recall(suggest[0], suggest[1]),
        "recall_short": _recall(short[0], short[1]),
        "recall_by_distance": distance_table,
        "recall_by_position": position_table,
    }


def average_precision(scores: list[float], labels: list[int]) -> float:
    """Average precision: going down the ranking (highest score first), the mean of the precision at each positive.

    Utterances with the same score form one level and are taken together: AP adds
    ``(new positives / all positives) * (precision after the level)`` per level, so ties are not ordered by luck.
    Raises ``ValueError`` if there is no positive.
    """
    n_pos = sum(labels)
    if n_pos == 0:
        raise ValueError("no positive labels: average precision is undefined")
    pairs: list[tuple[float, int]] = []
    for score, label in zip(scores, labels, strict=True):
        pairs.append((-score, label))
    pairs.sort()  # highest score first

    ap = 0.0
    true_pos = 0
    seen = 0
    i = 0
    while i < len(pairs):
        level = pairs[i][0]
        new_pos = 0
        while i < len(pairs) and pairs[i][0] == level:
            new_pos += pairs[i][1]
            seen += 1
            i += 1
        true_pos += new_pos
        ap += (new_pos / n_pos) * (true_pos / seen)
    return ap
