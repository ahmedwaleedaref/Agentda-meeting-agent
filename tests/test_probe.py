"""Tests for the position probes (task F). No network, no model, no real tokenizer."""

import random
from pathlib import Path

import pydantic
import pytest

from agentda.probe import (
    build_questions,
    choose_window,
    label_answer,
    line_position,
    load_probe_config,
    summarise,
    usable_lines,
)
from agentda.schema import Meeting, Utterance

REPO = Path(__file__).parent.parent
EXPERIMENTS = REPO / "tasks" / "F-p2-position-tests" / "experiments"

# The example window of the task discussion: the target is u47.
TEXTS: dict[str, str] = {
    "u41": "Okay , let's look at the case .",
    "u42": "Yeah .",
    "u43": "I think rubber would feel nicer in the hand .",
    "u44": "Mm-hmm .",
    "u45": "But rubber costs about two Euros more per unit .",
    "u46": "Right .",
    "u47": "Then we could use plastic with a rubber grip on the sides .",
    "u48": "Yeah .",
    "u49": "That fits the budget much better .",
    "u50": "Good , let's go with that .",
}


def count_words(text: str) -> int:
    """Stand-in token counter: one token per word."""
    return len(text.split())


def make_meeting(n_utterances: int) -> Meeting:
    """A meeting whose utterances are all different and 10 words long."""
    utterances: list[Utterance] = []
    for number in range(1, n_utterances + 1):
        text = f"this is sentence number {number} of the invented test meeting"
        utterances.append(
            Utterance(id=f"X.{number}", speaker="A", start_time=float(number), end_time=float(number), text=text)
        )
    return Meeting(id="X", source="toy", utterances=utterances)


# --- windows --------------------------------------------------------------------------------------


def test_window_is_full_and_never_over_the_size() -> None:
    counts = [30] * 20  # an 80-token window holds 2 whole lines (60); a third would make 90
    for seed in range(50):
        window = choose_window(counts, size=80, rng=random.Random(seed))
        assert window is not None
        first, end = window
        assert end - first == 2


def test_window_may_fill_the_size_exactly() -> None:
    assert choose_window([30, 30], size=60, rng=random.Random(0)) == (0, 2)


def test_no_window_when_meeting_is_too_short() -> None:
    assert choose_window([10, 10], size=50, rng=random.Random(0)) is None


def test_line_position_is_measured_in_tokens_inside_the_window() -> None:
    # window = lines 1..3 with 10 + 60 + 30 = 100 tokens; line 2 spans 10..70, middle = 40 -> 0.4
    assert line_position([500, 10, 60, 30], first=1, end=4, index=2) == pytest.approx(0.4)


def test_usable_lines_skip_short_marked_and_repeated_lines() -> None:
    texts = [
        "Yeah .",  # too short
        "one , two , three , four .",  # 8 parts, but only 4 words
        "we could <disfmarker> use a much stronger clip for the cover",  # marker
        "the same long sentence is said two times in here",  # repeated below
        "The same long sentence is said two times in here .",  # same words
        "only this line can be used as a target line",
    ]
    assert usable_lines(texts, first=0, end=6, min_words=8) == [5]


# --- labels ---------------------------------------------------------------------------------------


def test_exact_copy_is_correct() -> None:
    result = label_answer("  Then we could use plastic with a rubber grip on the sides .\n", "u47", TEXTS)
    assert result["label"] == "correct"


def test_copy_with_the_line_prefix_is_correct() -> None:
    result = label_answer("u47 [C]: Then we could use plastic with a rubber grip on the sides .", "u47", TEXTS)
    assert result["label"] == "correct"


def test_text_of_another_line_is_wrong_line_with_distance() -> None:
    result = label_answer("That fits the budget much better .", "u47", TEXTS)
    assert result["label"] == "wrong_line"
    assert result["copied_id"] == "u49"
    assert result["distance"] == 2


def test_repeated_line_counts_as_the_nearest_one() -> None:
    result = label_answer("Yeah .", "u47", TEXTS)  # u42 and u48
    assert result["copied_id"] == "u48"
    assert result["distance"] == 1


def test_line_before_the_target_has_negative_distance() -> None:
    assert label_answer("But rubber costs about two Euros more per unit .", "u47", TEXTS)["distance"] == -2


def test_shortened_target_is_changed_text() -> None:
    result = label_answer("We could use plastic with a rubber grip .", "u47", TEXTS)
    assert result["label"] == "changed_text"


def test_shortened_other_line_is_wrong_line() -> None:
    result = label_answer("Rubber costs about two Euros more .", "u47", TEXTS)
    assert result["label"] == "wrong_line"
    assert result["copied_id"] == "u45"


def test_text_from_nowhere_is_invented() -> None:
    assert label_answer("The team chose plastic and rubber.", "u47", TEXTS)["label"] == "invented"


def test_empty_answer_is_no_answer() -> None:
    assert label_answer(" \n", "u47", TEXTS)["label"] == "no_answer"


# --- questions ------------------------------------------------------------------------------------


def test_build_questions_covers_every_size_and_position() -> None:
    cfg = load_probe_config(EXPERIMENTS / "exp02_copy_dev" / "config.yaml")
    settings = cfg.probe.model_copy(update={"window_tokens": [400, 800], "min_meeting_tokens": 0})
    meeting = make_meeting(200)  # each line: 2 prefix words + 10 = 12 -> 2400 tokens
    questions = build_questions(meeting, settings, "{transcript}\nCopy {id}", count_words)
    # 2 sizes x 5 positions; 400 tokens = 33 lines, +-5% covers 3 or 4 of them; 800 = 66 lines, 6 or 7
    assert 2 * 5 * 3 <= len(questions) <= 2 * 5 * 4
    for question in questions:
        number = int(question["short_id"][1:])
        assert question['utterance_id'] == f"X.{number}"  # IDs of the full meeting, not restarted
        assert question["target"] == meeting.utterances[number - 1].text
        assert question["texts"][question["short_id"]] == question["target"]
        assert f"{question['short_id']} [A]: {question['target']}\n" in question['prompt']
        assert question['prompt'].endswith(f"Copy {question['short_id']}")
        assert question["actual_position"] == pytest.approx(question["position"], abs=0.05)
        assert question["n_window_tokens"] <= question["window_tokens"]


def test_build_questions_is_repeatable() -> None:
    cfg = load_probe_config(EXPERIMENTS / "exp01_copy_pilot" / "config.yaml")
    settings = cfg.probe.model_copy(update={"window_tokens": [400]})
    first = build_questions(make_meeting(200), settings, "{transcript} {id}", count_words)
    second = build_questions(make_meeting(200), settings, "{transcript} {id}", count_words)
    assert first == second
    assert len(first) == 5


def test_build_questions_skips_short_meetings_and_sizes_that_do_not_fit() -> None:
    cfg = load_probe_config(EXPERIMENTS / "exp01_copy_pilot" / "config.yaml")
    meeting = make_meeting(50)  # 600 tokens
    settings = cfg.probe.model_copy(update={"window_tokens": [400, 800], "min_meeting_tokens": 0})
    for question in build_questions(meeting, settings, "{transcript} {id}", count_words):
        assert question["window_tokens"] == 400
    settings = settings.model_copy(update={"min_meeting_tokens": 601})
    assert build_questions(meeting, settings, "{transcript} {id}", count_words) == []


def test_transcript_stays_verbatim_in_the_prompt() -> None:
    cfg = load_probe_config(EXPERIMENTS / "exp01_copy_pilot" / "config.yaml")
    settings = cfg.probe.model_copy(update={"window_tokens": [400]})
    meeting = make_meeting(200)
    for utterance in meeting.utterances:
        utterance.text += " {id}"
    for question in build_questions(meeting, settings, "{transcript}\nCopy {id}", count_words):
        assert f"[A]: {question['target']}\n" in question["prompt"]
        assert question["prompt"].count("{id}") == len(question["texts"])


# --- summary --------------------------------------------------------------------------------------


def make_records(n_correct: int, n_wrong: int, size: int, position: float) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for _ in range(n_correct):
        records.append({"window_tokens": size, "position": position, "label": "correct"})
    for _ in range(n_wrong):
        records.append({"window_tokens": size, "position": position, "label": "wrong_line"})
    return records


def test_summarise_rates_gap_and_pass() -> None:
    records = make_records(28, 0, 4000, 0.1) + make_records(26, 2, 4000, 0.5)
    summary = summarise(records, pass_overall=0.95, pass_position=0.90)[0]
    assert summary["window_tokens"] == 4000
    assert summary["n"] == 56
    assert summary["exact"] == pytest.approx(54 / 56)  # 0.964 >= 0.95
    assert summary["by_position"][1]["exact"] == pytest.approx(26 / 28)  # 0.929 >= 0.90
    assert summary["gap"] == pytest.approx(1 - 26 / 28)
    assert summary["labels"] == {"correct": 54, "wrong_line": 2}
    assert summary["passed"] is True


def test_summarise_fails_on_one_weak_position() -> None:
    records: list[dict[str, object]] = []
    for position in (0.1, 0.3, 0.7, 0.9):
        records += make_records(28, 0, 16000, position)
    records += make_records(25, 3, 16000, 0.5)  # overall 137/140 = 0.979, but 25/28 = 0.893 < 0.90
    assert summarise(records, pass_overall=0.95, pass_position=0.90)[0]["passed"] is False


# --- configs --------------------------------------------------------------------------------------


def test_experiment_configs_use_dev_data_and_existing_prompt() -> None:
    for name in ("exp01_copy_pilot", "exp02_copy_dev"):
        cfg = load_probe_config(EXPERIMENTS / name / "config.yaml")
        assert cfg.dataset.split in ("pilot", "dev")
        assert (REPO / cfg.probe.prompt).exists()


def test_misspelled_setting_is_an_error(tmp_path: Path) -> None:
    text = (EXPERIMENTS / "exp01_copy_pilot" / "config.yaml").read_text(encoding="utf-8")
    path = tmp_path / "config.yaml"
    path.write_text(text.replace("lines_per_position:", "line_per_position:"), encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        load_probe_config(path)
