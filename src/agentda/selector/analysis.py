"""Helpers for analysing selector predictions (``scripts/analyze_selector.py``).

- Length bins of dialogue acts (words after marker stripping).
- Split sentences: AMI often cuts one sentence into several dialogue acts. An act *continues* the previous one if
  both have the same speaker and the previous act does not end with ``.``, ``?`` or ``!``. A chain is a maximal
  run of such acts.
- Selection variants: share the highest score inside each chain; keep the neighbours of kept acts; a threshold
  that keeps a given share of all acts.
- Item coverage: a gold item is *touched* if at least one of its evidence acts is kept, *fully kept* if all are.
"""

import math

LENGTH_BINS = ["1-2", "3-5", "6-10", "11-20", "21+"]
SENTENCE_ENDS = ".?!"


def length_bin(words: int) -> str:
    """The ``LENGTH_BINS`` label of an act with ``words`` words."""
    if words <= 2:
        return "1-2"
    if words <= 5:
        return "3-5"
    if words <= 10:
        return "6-10"
    if words <= 20:
        return "11-20"
    return "21+"


def continues(texts: list[str], speakers: list[int], i: int) -> bool:
    """True if act ``i`` continues act ``i - 1``: same speaker, and act ``i - 1`` has no sentence end."""
    if i == 0 or speakers[i] != speakers[i - 1]:
        return False
    previous = texts[i - 1].strip()
    if previous == "":
        return False
    return previous[-1] not in SENTENCE_ENDS


def sentence_chains(texts: list[str], speakers: list[int]) -> list[tuple[int, int]]:
    """Maximal runs ``(start, end)`` of acts where each act after the first continues the previous one.

    Every act is in exactly one chain; most chains have length 1.
    """
    chains: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(texts) + 1):
        if i == len(texts) or not continues(texts, speakers, i):
            chains.append((start, i))
            start = i
    return chains


def chain_max(scores: list[float], chains: list[tuple[int, int]]) -> list[float]:
    """Every act's score replaced by the highest score in its chain."""
    shared: list[float] = []
    for score in scores:
        shared.append(score)
    for start, end in chains:
        top = scores[start]
        for i in range(start, end):
            if scores[i] > top:
                top = scores[i]
        for i in range(start, end):
            shared[i] = top
    return shared


def expand(kept: list[bool], before: int, after: int) -> list[bool]:
    """``kept`` plus the ``before`` acts before and the ``after`` acts after every kept act."""
    out: list[bool] = []
    for flag in kept:
        out.append(flag)
    for i, flag in enumerate(kept):
        if flag:
            for j in range(max(0, i - before), min(len(kept), i + after + 1)):
                out[j] = True
    return out


def _descending(value: float) -> float:
    """Sort key for a descending sort."""
    return -value


def threshold_for_fraction(scores: list[float], fraction: float) -> float:
    """The score of the ``ceil(fraction * n)``-th highest score: keeping ``score >= t`` keeps that share or more.

    Raises ``ValueError`` if ``scores`` is empty or ``fraction`` is not in ``(0, 1]``.
    """
    if not scores:
        raise ValueError("no scores")
    if fraction <= 0 or fraction > 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    ordered: list[float] = []
    for score in scores:
        ordered.append(score)
    ordered.sort(key=_descending)
    k = math.ceil(fraction * len(ordered) - 1e-9)
    return ordered[k - 1]


def item_coverage(groups: list[tuple[str, list[str]]], kept_ids: set[str]) -> tuple[int, int]:
    """``(touched, fully_kept)``: items with at least one, and with all, evidence acts in ``kept_ids``."""
    touched = 0
    fully_kept = 0
    for _, members in groups:
        n_kept = 0
        for utt_id in members:
            if utt_id in kept_ids:
                n_kept += 1
        if n_kept > 0:
            touched += 1
        if n_kept == len(members):
            fully_kept += 1
    return touched, fully_kept
