"""Tests for the selector analysis helpers (pure functions; expected values worked out by hand)."""

import pytest

from agentda.selector.analysis import (
    chain_max,
    continues,
    expand,
    item_coverage,
    length_bin,
    sentence_chains,
    threshold_for_fraction,
)

TEXTS = ["I mean it doesn't have to be on the flip ,", "it can be on the side somewhere .", "Can also be on the side .",
         "Yeah , the sides maybe is good", "Yeah ."]
SPEAKERS = [2, 2, 3, 1, 1]


def test_length_bin_edges() -> None:
    assert length_bin(2) == "1-2"
    assert length_bin(3) == "3-5"
    assert length_bin(10) == "6-10"
    assert length_bin(11) == "11-20"
    assert length_bin(21) == "21+"


def test_continues() -> None:
    assert continues(TEXTS, SPEAKERS, 1)  # same speaker, previous ends with ","
    assert not continues(TEXTS, SPEAKERS, 2)  # other speaker
    assert continues(TEXTS, SPEAKERS, 4)  # same speaker, previous has no punctuation at the end
    assert not continues(TEXTS, SPEAKERS, 0)


def test_continues_after_empty_act() -> None:
    assert not continues(["", "so"], [0, 0], 1)


def test_sentence_chains() -> None:
    assert sentence_chains(TEXTS, SPEAKERS) == [(0, 2), (2, 3), (3, 5)]


def test_chain_max() -> None:
    assert chain_max([0.9, 0.2, 0.3, 0.4, 0.1], [(0, 2), (2, 3), (3, 5)]) == [0.9, 0.9, 0.3, 0.4, 0.4]


def test_expand() -> None:
    kept = [False, True, False, False, True, False]
    assert expand(kept, 0, 1) == [False, True, True, False, True, True]
    assert expand(kept, 1, 0) == [True, True, False, True, True, False]


def test_threshold_for_fraction() -> None:
    scores = [0.1, 0.9, 0.5, 0.7]
    # 50% of 4 = 2 acts: the 2nd highest score is 0.7
    assert threshold_for_fraction(scores, 0.5) == 0.7
    # 30% of 4 = 1.2, rounded up to 2 acts
    assert threshold_for_fraction(scores, 0.3) == 0.7
    assert threshold_for_fraction(scores, 1.0) == 0.1


def test_threshold_for_fraction_bad_input() -> None:
    with pytest.raises(ValueError, match="fraction"):
        threshold_for_fraction([0.1], 0.0)
    with pytest.raises(ValueError, match="no scores"):
        threshold_for_fraction([], 0.5)


def test_item_coverage() -> None:
    groups = [("decisions", ["a", "b"]), ("problems", ["c"]), ("action_items", ["d", "e"])]
    # item 1 fully kept, item 2 fully kept, item 3 touched only
    assert item_coverage(groups, {"a", "b", "c", "d"}) == (3, 2)
    assert item_coverage(groups, set()) == (0, 0)
