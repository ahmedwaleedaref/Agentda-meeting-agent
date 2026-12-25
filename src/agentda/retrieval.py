"""BM25 search: find the lines of a meeting whose words best match an item's description. No LLM."""

import re

from bm25s import BM25

from agentda.schema import Meeting


def split_words(text: str) -> list[str]:
    """Lower-case words of ``text``, without markers such as ``<vocalsound>`` and without punctuation.

    AMI spells abbreviations as ``L_C_D_``; removing the underscores gives ``lcd``, as in the gold descriptions.
    """
    without_markers = re.sub(r"<[^>]*>", " ", text)
    return re.findall(r"[a-z0-9]+", without_markers.replace("_", "").lower())


def build_index(meeting: Meeting) -> BM25:
    """BM25 index with one entry per utterance, in meeting order (package defaults: Lucene, k1 1.5, b 0.75)."""
    lines: list[list[str]] = []
    for utterance in meeting.utterances:
        lines.append(split_words(utterance.text))
    index = BM25()
    index.index(lines, show_progress=False)
    return index


def _score(scored_line: tuple[float, str]) -> float:
    """Sort key: the BM25 score."""
    return scored_line[0]


def rank_lines(index: BM25, meeting: Meeting, query: str) -> list[str]:
    """Utterance IDs from best to worst match. The menu of an item is the first ``k`` of them.

    Lines that share no word with the query score 0 and are left out. Equal scores keep meeting order.
    """
    words = split_words(query)
    if not words:
        return []
    scored_lines: list[tuple[float, str]] = []
    for utterance, score in zip(meeting.utterances, index.get_scores(words), strict=True):
        if score > 0:
            scored_lines.append((float(score), utterance.id))
    scored_lines.sort(key=_score, reverse=True)

    ranked: list[str] = []
    for _score_value, utterance_id in scored_lines:
        ranked.append(utterance_id)
    return ranked


def evidence_ranks(evidence: list[str], ranked: list[str]) -> list[int | None]:
    """Place of every evidence line in the ranking (1 = best); ``None`` if it shares no word with the query."""
    ranks: list[int | None] = []
    for utterance_id in evidence:
        if utterance_id in ranked:
            ranks.append(ranked.index(utterance_id) + 1)
        else:
            ranks.append(None)
    return ranks


def recall_at(ranks: list[int | None], k: int) -> float:
    """Share of the evidence lines that are among the first ``k`` lines."""
    if not ranks:
        raise ValueError("recall needs at least one evidence line")
    found = 0
    for rank in ranks:
        if rank is not None and rank <= k:
            found += 1
    return found / len(ranks)
