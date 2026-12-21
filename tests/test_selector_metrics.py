"""Tests for the selector metrics (pure functions; expected values worked out by hand)."""

import pytest

pytest.importorskip("smi", reason="needs the selector extra: uv sync --extra selector")

from agentda.selector.metrics import (  # noqa: E402
    MeetingScores,
    average_precision,
    distance_bucket,
    evaluate,
    evidence_distances,
    select_top,
)


def test_average_precision() -> None:
    # 0.9 (pos): recall gain 1/2 at precision 1/1; 0.8 (neg): no gain; 0.7 (pos): gain 1/2 at precision 2/3
    # AP = 0.5 * 1 + 0.5 * 2/3 = 0.8333...
    assert average_precision([0.9, 0.8, 0.7], [1, 0, 1]) == pytest.approx(0.5 + 1 / 3)


def test_average_precision_counts_ties_together() -> None:
    # both utterances enter at 0.5: gain 1/1 at precision 1/2
    assert average_precision([0.5, 0.5], [1, 0]) == pytest.approx(0.5)


def test_select_top() -> None:
    # 4 utterances, 25% -> ceil(1.0) = 1 -> the 0.9 at index 1 (the earlier of the two 0.9s)
    assert select_top([0.1, 0.9, 0.5, 0.9], 0.25) == [0, 1, 0, 0]
    # 30% -> ceil(1.2) = 2 -> both 0.9s
    assert select_top([0.1, 0.9, 0.5, 0.9], 0.3) == [0, 1, 0, 1]


def test_distance_buckets() -> None:
    names: list[str] = []
    for distance in [1, 2, 3, 5, 6, 10, 11, 30, 31]:
        names.append(distance_bucket(distance))
    assert names == ["1", "2", "3-5", "3-5", "6-10", "6-10", "11-30", "11-30", ">30"]
    assert distance_bucket(None) == "alone"


def test_evidence_distances_take_the_nearest_partner() -> None:
    # positions a0 b1 c2 d3 e4 f5; d is 3 from a (decision) and 1 from e (problem) -> 1; f has no partner
    utt_ids = ["a", "b", "c", "d", "e", "f"]
    groups = [("decisions", ["a", "d"]), ("problems", ["d", "e"]), ("action_items", ["f"])]
    assert evidence_distances(utt_ids, groups) == {"a": 3, "d": 1, "e": 1, "f": None}


def one_meeting() -> MeetingScores:
    """10 utterances, gold u1 u2 u5 u9; decision {u1, u5}, problem {u2}, action {u9}."""
    utt_ids: list[str] = []
    for i in range(10):
        utt_ids.append(f"u{i}")
    labels = [0, 1, 1, 0, 0, 1, 0, 0, 0, 1]
    scores = [0.1, 0.9, 0.8, 0.7, 0.2, 0.3, 0.1, 0.1, 0.1, 0.6]
    groups = [("decisions", ["u1", "u5"]), ("problems", ["u2"]), ("action_items", ["u9"])]
    return MeetingScores("M", utt_ids, labels, scores, groups)


def test_evaluate_one_meeting() -> None:
    metrics = evaluate([one_meeting()], threshold=0.5, budgets=[0.2, 0.5])
    # selected (>= 0.5): u1 u2 u3 u9 -> 4; correct: u1 u2 u9 -> 3; gold 4
    assert metrics["n_selected"] == 4
    assert metrics["p"] == pytest.approx(3 / 4)
    assert metrics["r"] == pytest.approx(3 / 4)
    assert metrics["f1"] == pytest.approx(0.75)
    # random floor: 4 picked of 10 -> each gold utterance found with chance 0.4 -> 4 * 0.4 / 4 = 0.4
    assert metrics["random_floor_r"] == pytest.approx(0.4)
    # one group with 2+ members, {u1, u5}; u5 (0.3) not selected -> 0 / 1
    assert metrics["n_pair_groups"] == 1
    assert metrics["pair_recall"] == 0.0
    # u1 and u5 are 4 apart -> "3-5": 1 of 2 selected; u2 and u9 are alone: 2 of 2
    by_distance = metrics["recall_by_distance"]
    assert by_distance["3-5"] == {"gold": 2, "selected": 1, "recall": 0.5}
    assert by_distance["alone"] == {"gold": 2, "selected": 2, "recall": 1.0}
    assert by_distance["1"] == {"gold": 0, "selected": 0, "recall": 0.0}
    # n = 10, so the decile is the index: u5 (decile 5) is the one missed
    assert metrics["recall_by_position"]["5"]["recall"] == 0.0
    assert metrics["recall_by_position"]["9"]["recall"] == 1.0
    # budget 0.2 -> top 2: u1 u2 -> 2 / 4; budget 0.5 -> top 5: u1 u2 u3 u9 u5 -> 4 / 4
    assert metrics["recall_at_budget"] == {"0.2": 0.5, "0.5": 1.0}
    # AP, levels highest first (gain 1/4 per positive): 0.9 + -> 1/4 * 1/1; 0.8 + -> 1/4 * 2/2; 0.7 -;
    # 0.6 + -> 1/4 * 3/4; 0.3 + -> 1/4 * 4/5; then only negatives -> 0.25 + 0.25 + 0.1875 + 0.2 = 0.8875
    assert metrics["average_precision"] == pytest.approx(0.8875)


def test_evaluate_sums_counts_over_meetings() -> None:
    # the same meeting twice under other IDs: micro numbers equal the single-meeting ones
    first = one_meeting()
    second = one_meeting()
    renamed: list[str] = []
    for utt_id in second.utt_ids:
        renamed.append("N" + utt_id)
    second.utt_ids = renamed
    second.groups = [("decisions", ["Nu1", "Nu5"]), ("problems", ["Nu2"]), ("action_items", ["Nu9"])]
    metrics = evaluate([first, second], threshold=0.5, budgets=[0.2])
    assert metrics["n_gold"] == 8
    assert metrics["r"] == pytest.approx(6 / 8)
    assert metrics["recall_by_distance"]["3-5"]["gold"] == 4
