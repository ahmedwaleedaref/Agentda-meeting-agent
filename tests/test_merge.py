"""Tests for the merge of duplicate items (task E). Hand-made items and scripted labels: no LLM, no entailment model."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentda.ledger import merge
from agentda.ledger.ledger import LedgerItem
from agentda.ledger.merge import ComparedPair, find_owner_words, merge_duplicates
from agentda.ledger.operations import ItemType
from agentda.llm.client import LLMConfig, Message
from agentda.loaders.ami import load_meeting
from agentda.pipelines import p2_ledger
from agentda.runs import load_run_config

REPO = Path(__file__).parent.parent
TOY_MEETING = REPO / "tests/fixtures/toy/TOY01a"
PARALLEL_CONFIG = REPO / "tasks/E-p2-parallel-merge/experiments/exp01_entailment_merge_pilot/config.yaml"
OWNER_WORDS = {"industrial", "marketing", "designer", "expert"}

YELLOW = "The case will be yellow."
YELLOW_AGAIN = "Yellow was chosen for the case."
YELLOW_DETAIL = "The case will be yellow if the budget allows it."
CLIP = "The cover will get a stronger clip."
CLIP_AGAIN = "A stronger clip was chosen for the cover."


def scripted_labels(pairs: list[tuple[str, str]], model_name: str) -> list[str]:
    """Stands in for the entailment model: knows only the sentences above."""
    entailed = {
        (YELLOW, YELLOW_AGAIN),
        (YELLOW_AGAIN, YELLOW),
        (YELLOW_DETAIL, YELLOW),
        (CLIP, CLIP_AGAIN),
        (CLIP_AGAIN, CLIP),
    }
    labels: list[str] = []
    for premise, hypothesis in pairs:
        if premise == hypothesis or (premise, hypothesis) in entailed:
            labels.append("entailment")
        else:
            labels.append("neutral")
    return labels


@pytest.fixture(autouse=True)
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the entailment model, so the tests need neither the extra nor the network."""
    monkeypatch.setattr(merge, "entailment_labels", scripted_labels)


def make_item(item_id: str, item_type: ItemType, desc: str, evidence: list[str]) -> LedgerItem:
    """A draft item as the ledger holds it after the last chunk."""
    return LedgerItem(id=item_id, type=item_type, desc=desc, evidence=evidence, first_chunk=1)


def run_merge(*items: LedgerItem) -> list[ComparedPair]:
    """Merge the items with the scripted model."""
    return merge_duplicates(list(items), OWNER_WORDS, "scripted")


# --- merge rules ----------------------------------------------------------------------------------


def test_paraphrases_are_merged_into_the_earliest_item() -> None:
    first = make_item("D1", "decision", YELLOW, ["u2", "u4"])
    other = make_item("D2", "decision", CLIP, ["u9"])
    recap = make_item("D3", "decision", YELLOW_AGAIN, ["u90", "u4"])
    repeat = make_item("D4", "decision", YELLOW, ["u120"])
    run_merge(first, other, recap, repeat)

    assert recap.merged_into == "D1"
    assert repeat.merged_into == "D1"
    assert first.merged_into is None
    assert other.merged_into is None
    assert first.desc == YELLOW
    assert first.evidence == ["u2", "u4", "u90", "u120"]


def test_one_way_entailment_is_logged_but_not_merged() -> None:
    first = make_item("D1", "decision", YELLOW, ["u2"])
    detail = make_item("D2", "decision", YELLOW_DETAIL, ["u50"])
    logged = run_merge(first, detail)

    assert detail.merged_into is None
    assert first.evidence == ["u2"]
    assert len(logged) == 1
    assert logged[0].is_one_way()
    assert (logged[0].first_to_second, logged[0].second_to_first) == ("neutral", "entailment")


def test_types_are_never_merged() -> None:
    first = make_item("D1", "decision", YELLOW, ["u1"])
    second = make_item("P1", "problem", YELLOW, ["u1"])
    assert run_merge(first, second) == []
    assert second.merged_into is None


def test_action_items_of_different_owners_are_never_merged(monkeypatch: pytest.MonkeyPatch) -> None:
    def always_entailed(pairs: list[tuple[str, str]], model_name: str) -> list[str]:
        return ["entailment"] * len(pairs)

    monkeypatch.setattr(merge, "entailment_labels", always_entailed)
    first = make_item("A1", "action_item", "The Industrial Designer will prepare a presentation.", ["u1"])
    second = make_item("A2", "action_item", "The Marketing Expert will prepare a presentation.", ["u2"])
    same_owner = make_item("A3", "action_item", "The Industrial Designer will prepare the presentation.", ["u3"])
    run_merge(first, second, same_owner)
    assert second.merged_into is None
    assert same_owner.merged_into == "A1"


def test_cancelled_items_are_left_out_of_the_merge() -> None:
    first = make_item("D1", "decision", YELLOW, ["u1"])
    first.status = "cancelled"
    second = make_item("D2", "decision", YELLOW, ["u50"])
    run_merge(first, second)
    assert second.merged_into is None


def test_owner_words_come_from_roles_not_speaker_letters() -> None:
    # Speaker letters must stay out: the letter A would match the article "a".
    words = find_owner_words(load_meeting(TOY_MEETING))
    assert words == {"project", "manager", "industrial", "designer", "marketing", "expert"}


# --- the parallel writer end to end ---------------------------------------------------------------


def new_item(evidence: str, quote: str, desc: str) -> dict[str, Any]:
    """A ``new_item`` decision as the model would write it."""
    return {"op": "new_item", "type": "decision", "evidence": [evidence], "quote": quote, "desc": desc}


@pytest.mark.parametrize("merge_model", [None, "scripted"])
def test_parallel_writer_merges_across_chunks(monkeypatch: pytest.MonkeyPatch, merge_model: str | None) -> None:
    """Chunks do not see each other's items, and only the merge switch decides if the repeat survives."""
    monkeypatch.chdir(REPO)
    answers = [
        [new_item("u4", "go with the stronger clip", CLIP)],
        [new_item("u7", "yellow case then", CLIP_AGAIN)],
    ]
    prompts: list[str] = []

    def scripted_chat(messages: list[Message], cfg: LLMConfig) -> tuple[str, dict[str, Any]]:
        prompts.append(messages[0]["content"])
        return json.dumps({"operations": answers[len(prompts) - 1]}), {"finish_reason": "stop"}

    def no_loading(name: str) -> None:
        assert name == "scripted"

    monkeypatch.setattr(p2_ledger, "chat", scripted_chat)
    monkeypatch.setattr(p2_ledger, "load_model", no_loading)
    cfg = load_run_config(PARALLEL_CONFIG)
    assert cfg.pipeline.ledger is not None
    assert cfg.pipeline.ledger.merge_model == "microsoft/deberta-large-mnli"
    cfg.pipeline.ledger.merge_model = merge_model
    cfg.pipeline.ledger.chunk_tokens = 110  # cuts the toy meeting (10 utterances) into 2 chunks

    ann, info = p2_ledger.run(load_meeting(TOY_MEETING), cfg)

    assert len(prompts) == 2
    assert CLIP not in prompts[1]
    assert info["counts"]["items"] == 2
    if merge_model is None:
        assert len(ann.decisions) == 2
        assert info["output_ids"]["decisions"] == ["D1", "D2"]
        assert info["counts"]["merged"] == 0
        assert info["entailed_pairs"] == []
    else:
        assert len(ann.decisions) == 1
        assert len(ann.decisions[0].evidence) == 2  # u4 and u7, as AMI IDs
        assert info["output_ids"]["decisions"] == ["D1"]
        assert info["counts"]["merged"] == 1
        assert len(info["entailed_pairs"]) == 1
