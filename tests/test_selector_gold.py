"""Tests for the selector's gold targets and speaker features, on the toy meeting TOY01a.

Toy meeting in time order (index: utterance, speaker); act 5 is written before act 4 in the file
but starts later, so the loader puts act 4 first:
    0: 1 A   1: 2 B   2: 3 C   3: 4 A   4: 5 B   5: 6 C   6: 7 A   7: 8 A   8: 9 B   9: 10 A
Gold items: problem s.2 -> acts 2, 3; decision s.3 -> acts 3, 4; decision s.4 -> no links;
action s.5 -> acts 8, 9; s.1 is an "abstract" sentence (skipped).
"""

from pathlib import Path

import pytest

from agentda.loaders.ami import load_ann, load_meeting
from agentda.schema import Decision, MeetingAnn
from agentda.selector.features import same_as_previous, speaker_indices
from agentda.selector.gold import evidence_groups, selector_labels

TOY = Path(__file__).parent / "fixtures" / "toy" / "TOY01a"


def uid(n: int, speaker: str) -> str:
    """Original dialogue-act ID of toy utterance ``n``."""
    return f"TOY01a.{speaker}.dialog-act.toy.{n}"


def test_labels_are_the_union_of_evidence() -> None:
    meeting = load_meeting(TOY)
    labels = selector_labels(meeting, load_ann(TOY))
    in_order: list[int] = []
    for utterance in meeting.utterances:
        in_order.append(labels[utterance.id])
    # evidence = {2, 3} | {3, 4} | {8, 9} = acts 2, 3, 4, 8, 9 -> indices 1, 2, 3, 7, 8
    assert in_order == [0, 1, 1, 1, 0, 0, 0, 1, 1, 0]


def test_abstract_sentence_evidence_is_not_a_label() -> None:
    # act 6 is linked only to the "abstract" sentence s.1, which is not an item
    labels = selector_labels(load_meeting(TOY), load_ann(TOY))
    assert labels[uid(6, "C")] == 0


def test_unknown_evidence_id_raises() -> None:
    meeting = load_meeting(TOY)
    ann = MeetingAnn(id="TOY01a", source="ami", decisions=[Decision(desc="x", evidence=["TOY01a.Z.nope"])])
    with pytest.raises(ValueError, match="not in the meeting"):
        selector_labels(meeting, ann)


def test_groups_keep_items_apart_and_skip_empty_ones() -> None:
    groups = evidence_groups(load_ann(TOY))
    # ITEM_TYPES order: action_items, decisions, problems; decision s.4 has no evidence and is skipped
    assert groups == [
        ("action_items", [uid(8, "A"), uid(9, "B")]),
        ("decisions", [uid(3, "C"), uid(4, "A")]),
        ("problems", [uid(2, "B"), uid(3, "C")]),
    ]


def test_groups_drop_a_repeated_id() -> None:
    ann = MeetingAnn(id="M", source="ami", decisions=[Decision(desc="x", evidence=["a", "b", "a"])])
    assert evidence_groups(ann) == [("decisions", ["a", "b"])]


def test_speaker_indices_by_first_appearance() -> None:
    # speakers in order: A B C A B C A A B A -> A = 0, B = 1, C = 2
    assert speaker_indices(load_meeting(TOY), max_speakers=8) == [0, 1, 2, 0, 1, 2, 0, 0, 1, 0]


def test_too_many_speakers_raises() -> None:
    with pytest.raises(ValueError, match="3 speakers"):
        speaker_indices(load_meeting(TOY), max_speakers=2)


def test_same_as_previous() -> None:
    # only index 7 (act 8, A) follows the same speaker (act 7, A)
    assert same_as_previous(load_meeting(TOY)) == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
