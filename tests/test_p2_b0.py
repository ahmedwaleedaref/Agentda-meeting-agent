"""Tests for the P2-B0 pipeline. The model is replaced by a list of prepared answers."""

from pathlib import Path
from typing import Any

import pytest

from agentda.llm.client import LLMConfig, Message
from agentda.pipelines import p2_b0
from agentda.runs import DatasetConfig, PipelineConfig, RunConfig, prompt_hashes
from agentda.schema import Meeting, MeetingAnn, Utterance

REPO = Path(__file__).parent.parent
WRITER = "prompts/p2_b0_writer/v001.md"
SELECT = "prompts/p2_b0_select/v001.md"
ONE_DECISION = '{"decisions": [{"desc": "The remote will have a power button."}], "problems": [], "action_items": []}'


def make_config(menu_size: int = 10) -> RunConfig:
    """A run config for the pipeline."""
    return RunConfig(
        name="toy",
        dataset=DatasetConfig(name="toy", root="", split_file="", split="", data_version="v1"),
        pipeline=PipelineConfig(
            name="p2_b0", prompt=WRITER, select_prompt=SELECT, menu_size=menu_size, speaker_info=True
        ),
        llm=LLMConfig(base_url="http://none", api_key_env="NONE", model="toy"),
    )


def make_meeting() -> Meeting:
    """Three lines that share words with ONE_DECISION (u1, u3, u4), and one that does not (u2)."""
    texts = ["is the battery inside", "yeah", "so we include a power button", "a button is nice"]
    utterances: list[Utterance] = []
    for number, text in enumerate(texts, start=1):
        utterance = Utterance(
            id=f"ami.{number}", speaker="A", start_time=number, end_time=number, text=text, speaker_role="Project Manager"
        )
        utterances.append(utterance)
    return Meeting(id="M1", source="toy", utterances=utterances)


def run_with(
    monkeypatch: pytest.MonkeyPatch, answers: list[str], cfg: RunConfig
) -> tuple[MeetingAnn, dict[str, Any], list[list[Message]]]:
    """Run the pipeline; the n-th call gets the n-th answer. Also returns the messages of every call."""
    monkeypatch.chdir(REPO)
    calls: list[list[Message]] = []

    def fake_chat(messages: list[Message], _cfg: LLMConfig) -> tuple[str, dict[str, Any]]:
        calls.append(list(messages))
        return answers[len(calls) - 1], {"finish_reason": "stop"}

    monkeypatch.setattr(p2_b0, "chat", fake_chat)
    ann, info = p2_b0.run(make_meeting(), cfg)
    assert len(calls) == len(answers)
    return ann, info, calls


def test_item_gets_the_picked_evidence_with_original_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    ann, info, calls = run_with(monkeypatch, [ONE_DECISION, '{"evidence": ["u3"]}'], make_config())
    assert ann.id == "M1"
    assert ann.decisions[0].desc == "The remote will have a power button."
    assert ann.decisions[0].evidence == ["ami.3"]
    assert info["items"][0]["status"] == "supported"
    assert info["items"][0]["menu"][0] == "ami.3"  # best match first in the saved menu
    assert "u2 [A, Project Manager]: yeah" in calls[0][0]["content"]  # the writer sees the whole meeting


def test_selection_prompt_shows_the_item_and_its_menu_in_meeting_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _ann, _info, calls = run_with(monkeypatch, [ONE_DECISION, '{"evidence": []}'], make_config())
    prompt = calls[1][0]["content"]
    menu = (
        "u1 [A, Project Manager]: is the battery inside\n"
        "u3 [A, Project Manager]: so we include a power button\n"
        "u4 [A, Project Manager]: a button is nice\n"
    )
    assert menu in prompt
    assert "Type: decision\n" in prompt
    assert "Description: The remote will have a power button.\n" in prompt
    assert "{" not in prompt.replace('{"evidence": ["u12", "u13"]}', "")  # every placeholder is filled


def test_id_outside_the_menu_is_dropped_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    # u2 is in the meeting but not in the menu; u3 is given twice.
    ann, info, _calls = run_with(monkeypatch, [ONE_DECISION, '{"evidence": ["u2", "u3", "u3"]}'], make_config())
    assert ann.decisions[0].evidence == ["ami.3"]
    assert info["n_invalid_ids"] == 1


def test_menu_size_limits_the_menu(monkeypatch: pytest.MonkeyPatch) -> None:
    _ann, info, _calls = run_with(monkeypatch, [ONE_DECISION, '{"evidence": []}'], make_config(menu_size=1))
    assert info["items"][0]["menu"] == ["ami.3"]


def test_item_without_evidence_is_kept_and_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    ann, info, _calls = run_with(monkeypatch, [ONE_DECISION, '{"evidence": []}'], make_config())
    assert len(ann.decisions) == 1
    assert ann.decisions[0].evidence == []
    assert info["items"][0]["status"] == "none_picked"


def test_item_with_an_empty_menu_needs_no_selection_call(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = '{"problems": [{"desc": "Zebra?"}]}'
    ann, info, _calls = run_with(monkeypatch, [answer], make_config())
    assert ann.problems[0].evidence == []
    assert info["items"][0]["status"] == "empty_menu"


def test_broken_answers_are_asked_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = ["no json", ONE_DECISION, '{"evidence": "u3"}', '{"evidence": ["u3"]}']
    ann, info, calls = run_with(monkeypatch, answers, make_config())
    assert ann.decisions[0].evidence == ["ami.3"]
    assert len(info["failures"]) == 2
    assert len(calls[1]) == 3  # prompt, broken answer, request to repair it


def test_selection_that_fails_twice_keeps_the_item(monkeypatch: pytest.MonkeyPatch) -> None:
    ann, info, _calls = run_with(monkeypatch, [ONE_DECISION, "no", "no"], make_config())
    assert ann.decisions[0].evidence == []
    assert info["items"][0]["status"] == "failed"


def test_writer_that_fails_twice_gives_an_empty_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    ann, info, _calls = run_with(monkeypatch, ["no", "no"], make_config())
    assert ann == MeetingAnn(id="M1", source="toy")
    assert len(info["failures"]) == 2


def test_both_prompts_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    assert list(prompt_hashes(make_config().pipeline)) == [WRITER, SELECT]
