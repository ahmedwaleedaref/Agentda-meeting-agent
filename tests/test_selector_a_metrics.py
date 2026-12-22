"""Tests for selector_a metrics (pure Python). Every expected number is computed by hand in the comments."""

import pytest

from agentda.selector_a.metrics import (
    MeetingScores,
    distance_bucket,
    evaluate,
    evidence_distances,
    pick_threshold,
    prf,
    select_at,
    select_top,
)


def test_pick_threshold() -> None:
    scores = [0.9, 0.2, 0.8, 0.1, 0.5]
    labels = [1, 0, 1, 0, 1]
    # Positive scores high to low: 0.9, 0.8, 0.5. Recall 0.6 needs ceil(0.6 * 3) = 2 of them -> t = 0.8.
    assert pick_threshold(scores, labels, 0.6) == 0.8
    assert pick_threshold(scores, labels, 1.0) == 0.5  # all 3 -> the lowest positive
    # 10 positives 1.0, 0.9, ..., 0.1: recall 0.9 needs 9 (not 10: 0.9 * 10 rounds to 9.000000000000002) -> 0.2.
    ten = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    assert pick_threshold(ten, [1] * 10, 0.9) == 0.2
    with pytest.raises(ValueError):
        pick_threshold([0.5], [0], 0.9)


def test_select_at_and_top() -> None:
    assert select_at([0.3, 0.9, 0.5], 0.5) == [0, 1, 1]  # >= threshold
    # Top ceil(0.5 * 4) = 2: 0.9 (index 1), then the tie 0.3 goes to the earlier index 0.
    assert select_top([0.3, 0.9, 0.3, 0.1], 0.5) == [1, 1, 0, 0]


def test_evidence_distances_and_buckets() -> None:
    # Positions a=0 ... f=5. a: only c (2). c: a (2) or f (3) -> 2. f: c (3). e: alone.
    distances = evidence_distances(["a", "b", "c", "d", "e", "f"], [["a", "c"], ["c", "f"], ["e"]])
    assert distances == {"a": 2, "c": 2, "f": 3, "e": None}
    expected = {1: "1", 2: "2", 3: "3-5", 6: "6-10", 30: "11-30", 31: ">30", None: "alone"}
    for distance, bucket in expected.items():
        assert distance_bucket(distance) == bucket


def test_prf() -> None:
    assert prf(selected=4, gold=2, hits=2) == (0.5, 1.0, pytest.approx(2 / 3))
    assert prf(selected=0, gold=0, hits=0) == (0.0, 0.0, 0.0)


def test_evaluate_hand_meeting() -> None:
    ids = ["u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8", "u9"]
    meeting = MeetingScores(
        utt_ids=ids,
        labels=[0, 1, 1, 0, 0, 0, 0, 1, 0, 0],  # gold: u1, u2, u7
        scores=[0.1, 0.9, 0.4, 0.8, 0.1, 0.1, 0.1, 0.7, 0.1, 0.1],
        groups=[["u1", "u2"], ["u7"]],
        da_labels=["inf", "sug", "inf", "inf", "inf", "inf", "inf", "inf", "inf", "inf"],
        n_words=[5, 5, 5, 5, 5, 5, 5, 1, 5, 5],
    )
    m = evaluate([meeting], threshold=0.5, budgets=[0.2])
    # Selected at 0.5: u1, u3, u7 -> 3 selected, 2 hits (u1, u7) -> P = R = F1 = 2/3; 3 of 10 selected.
    assert m["p"] == pytest.approx(2 / 3)
    assert m["r"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["selected_fraction"] == pytest.approx(0.3)
    # Random 3 of 10: each gold kept with probability 3/10 -> expected recall 0.3.
    assert m["random_floor_r"] == pytest.approx(0.3)
    # Ranking u1+ (1/1), u3-, u7+ (2/3), u2+ (3/4), then a tie of negatives -> AP = (1 + 2/3 + 3/4) / 3 = 29/36.
    assert m["average_precision"] == pytest.approx(29 / 36)
    # Top ceil(0.2 * 10) = 2: u1, u3 -> 1 of 3 gold.
    assert m["r_at_budget"]["0.2"] == pytest.approx(1 / 3)
    # Item {u1, u2}: u2 not selected -> 0 of 1 multi-utterance items fully kept. {u7} alone does not count.
    assert m["pair_recall"] == 0.0
    # u1 and u2 are 1 turn apart (u1 kept, u2 not); u7 is alone (kept).
    assert m["recall_by_distance"]["1"] == {"gold": 2, "selected": 1, "recall": 0.5}
    assert m["recall_by_distance"]["alone"] == {"gold": 1, "selected": 1, "recall": 1.0}
    # Deciles of 10 utterances: u1 -> 1, u2 -> 2, u7 -> 7.
    assert m["recall_by_position"]["2"] == {"gold": 1, "selected": 0, "recall": 0.0}
    assert m["recall_by_position"]["7"] == {"gold": 1, "selected": 1, "recall": 1.0}
    # Extras: u1 is a gold "sug" act (kept); u7 is a gold 1-word turn (kept).
    assert m["recall_suggest"] == {"gold": 1, "selected": 1, "recall": 1.0}
    assert m["recall_short"] == {"gold": 1, "selected": 1, "recall": 1.0}
