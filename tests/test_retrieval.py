"""Tests for the BM25 search and its recall. Expected numbers are worked out by hand in the comments."""

import pytest

from agentda.retrieval import build_index, evidence_ranks, rank_lines, recall_at, split_words
from agentda.schema import Meeting, Utterance


def make_meeting(texts: list[str]) -> Meeting:
    """A meeting whose lines have the IDs ``a1``, ``a2``, ..."""
    utterances: list[Utterance] = []
    for number, text in enumerate(texts, start=1):
        utterances.append(Utterance(id=f"a{number}", speaker="A", start_time=number, end_time=number, text=text))
    return Meeting(id="M1", source="toy", utterances=utterances)


def search(texts: list[str], query: str) -> list[str]:
    """Rank the lines of a toy meeting for one query."""
    meeting = make_meeting(texts)
    return rank_lines(build_index(meeting), meeting, query)


def test_split_words_removes_case_punctuation_and_markers() -> None:
    assert split_words("Um <disfmarker> the Power button , okay ?") == ["um", "the", "power", "button", "okay"]


def test_split_words_joins_spelled_out_letters() -> None:
    # AMI writes "LCD" as "L_C_D_"; the gold descriptions write "LCD".
    assert split_words("an L_C_D_ screen") == ["an", "lcd", "screen"]


def test_line_with_more_shared_words_comes_first() -> None:
    texts = ["the button is red", "yeah", "we include a power button"]
    assert search(texts, "The remote will have a power button.")[0] == "a3"


def test_rare_word_counts_more_than_common_word() -> None:
    # "remote" is in three lines, "teletext" in one; all lines have two words.
    texts = ["remote one", "remote two", "remote three", "teletext four"]
    assert search(texts, "teletext remote")[0] == "a4"


def test_line_without_shared_words_is_left_out() -> None:
    assert search(["power button", "yeah sounds good"], "power button") == ["a1"]


def test_equal_scores_keep_meeting_order() -> None:
    assert search(["power on", "yeah", "power on"], "power") == ["a1", "a3"]


def test_query_without_words_or_matches_finds_nothing() -> None:
    assert search(["power button"], "...") == []
    assert search(["power button"], "zebra") == []


def test_evidence_ranks_count_from_one_and_mark_missing_lines() -> None:
    assert evidence_ranks(["a1", "a7", "a9"], ["a7", "a3", "a1"]) == [3, 1, None]


def test_recall_at_counts_only_ranks_inside_the_menu() -> None:
    # Ranks 1 and 10 are in a menu of 10; rank 11 and the missing line are not: 2 / 4.
    assert recall_at([1, 10, 11, None], 10) == pytest.approx(2 / 4)


def test_recall_at_needs_evidence() -> None:
    with pytest.raises(ValueError):
        recall_at([], 10)
