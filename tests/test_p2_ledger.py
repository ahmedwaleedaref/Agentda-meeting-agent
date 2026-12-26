"""Tests for chunking, prompt building, the ledger configs and the whole pipeline (no network)."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentda.ledger.config import LedgerConfig
from agentda.ledger.ledger import Ledger
from agentda.llm.client import LLMConfig, Message
from agentda.loaders.ami import load_meeting
from agentda.pipelines import p2_ledger
from agentda.pipelines.chunks import CHARS_PER_TOKEN, plan_chunks
from agentda.pipelines.p2_ledger import build_prompt
from agentda.prompts import fill_template, read_prompt
from agentda.runs import finish_meta, load_run_config, prompt_hashes

REPO = Path(__file__).parent.parent
LEDGER_CONFIGS = [REPO / "configs/base/p2_ledger_ami.yaml", REPO / "configs/smoke/p2_ledger_gemini.yaml"]
LEDGER_CONFIGS.extend(sorted((REPO / "tasks/D-p2-ledger-writer/experiments").glob("*/config.yaml")))
LEDGER_CONFIGS.extend(sorted((REPO / "tasks/E-p2-parallel-merge/experiments").glob("*/config.yaml")))


@pytest.fixture(autouse=True)
def in_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prompt paths in configs are relative to the repo root."""
    monkeypatch.chdir(REPO)


# --- chunks ---------------------------------------------------------------------------------------


def test_chunks_cover_every_utterance_once_and_in_order() -> None:
    lines: list[str] = []
    texts: dict[str, str] = {}
    for number in range(1, 101):
        texts[f"u{number}"] = "word " * (number % 7 + 1)
        lines.append(f"u{number} [A]: {texts[f'u{number}']}")
    chunks = plan_chunks(lines, texts, chunk_tokens=200)

    all_lines: list[str] = []
    all_texts: dict[str, str] = {}
    for number, chunk in enumerate(chunks, start=1):
        assert chunk.number == number
        all_lines.extend(chunk.lines)
        all_texts.update(chunk.texts)
    assert len(chunks) > 1
    assert all_lines == lines
    assert all_texts == texts


def test_chunk_count_and_equal_sizes() -> None:
    lines = ["x" * 99] * 10  # 10 lines x (99 + 1 newline) = 1000 characters
    texts: dict[str, str] = {}
    for number in range(1, 11):
        texts[f"u{number}"] = "x"
    chunk_tokens = round(500 / CHARS_PER_TOKEN) + 1  # just over 500 characters -> ceil(1000 / 500+) = 2 chunks
    chunks = plan_chunks(lines, texts, chunk_tokens)
    assert [len(chunks[0].lines), len(chunks[1].lines)] == [5, 5]


def test_empty_meeting_has_no_chunks() -> None:
    assert plan_chunks([], {}, chunk_tokens=4000) == []


# --- templates ------------------------------------------------------------------------------------


def test_fill_template_leaves_json_and_inserted_text_alone() -> None:
    template = 'Return {"operations": []}. {chunk}'
    assert fill_template(template, {"chunk": "say {chunk}"}) == 'Return {"operations": []}. say {chunk}'


@pytest.mark.parametrize("values", [{}, {"chunk": "a", "ledger": "b"}])
def test_fill_template_rejects_missing_or_unused_values(values: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="placeholders"):
        fill_template("{chunk}", values)


# --- configs and prompts --------------------------------------------------------------------------


@pytest.mark.parametrize("path", LEDGER_CONFIGS, ids=str)
def test_prompt_matches_the_switches(path: Path) -> None:
    """Every configured prompt file exists, and the prompt explains exactly the enabled operations."""
    cfg = load_run_config(path)
    settings = cfg.pipeline.ledger
    assert isinstance(settings, LedgerConfig)

    texts = {"u1": "Okay ."}
    chunk = plan_chunks(["u1 [B]: Okay ."], texts, settings.chunk_tokens)[0]
    ledger = Ledger(enabled=set(settings.operations), check_quotes=settings.check_quotes)
    prompt = build_prompt(read_prompt(cfg.pipeline.prompt), settings, "- B, Project Manager", ledger, chunk, 1)

    assert "u1 [B]: Okay ." in prompt
    assert ("- B, Project Manager" in prompt) == (settings.speakers is not None)
    assert ("## Ledger" in prompt) == (settings.view is not None)
    for operation in ("new_item", "update", "mention", "cancel", "link"):
        assert (f'"op": "{operation}"' in prompt) == (operation in settings.operations)


def test_every_prompt_file_is_hashed() -> None:
    cfg = load_run_config(LEDGER_CONFIGS[0])
    # frame + 3 prefix files + 5 operations + speakers + view = 11
    assert len(prompt_hashes(cfg.pipeline)) == 11


def test_finish_meta_sums_counts() -> None:
    info_a = {"n_invalid_ids": 0, "failures": [], "usage": [], "counts": {"operations": 5, "rejected": 1}}
    info_b = {"n_invalid_ids": 0, "failures": [], "usage": [], "counts": {"operations": 3}}
    meta = finish_meta({}, {"A": info_a, "B": info_b}, n_expected=2)
    assert meta["counts"] == {"operations": 8, "rejected": 1}  # 5 + 3, 1 + 0


# --- the whole pipeline ---------------------------------------------------------------------------


def test_pipeline_retries_and_every_item_can_be_traced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two chunks with scripted answers; the first answer is unusable, so chunk 1 needs two calls."""
    clip = {
        "op": "new_item",
        "type": "decision",
        "evidence": ["u4"],
        "quote": "go with the stronger clip",
        "desc": "The cover gets a stronger clip.",
    }
    yellow = {
        "op": "new_item",
        "type": "decision",
        "evidence": ["u7"],
        "quote": "yellow case then",
        "desc": "The case will be yellow.",
    }
    cancel_clip = {
        "op": "cancel",
        "item": "D1",
        "evidence": ["u7"],
        "quote": "yellow case then",
        "reason": "reversed",
    }
    answers = [
        "Sorry, I cannot do that.",
        json.dumps({"operations": [clip]}),
        json.dumps({"operations": [cancel_clip, yellow]}),
    ]
    requests: list[list[Message]] = []

    def scripted_chat(messages: list[Message], cfg: LLMConfig) -> tuple[str, dict[str, Any]]:
        requests.append(list(messages))
        call_number = len(requests)
        return answers[call_number - 1], {"finish_reason": "stop", "cache_key": f"call-{call_number}"}

    monkeypatch.setattr(p2_ledger, "chat", scripted_chat)
    cfg = load_run_config(LEDGER_CONFIGS[0])
    assert cfg.pipeline.ledger is not None
    cfg.pipeline.ledger.chunk_tokens = 110  # cuts the toy meeting (10 utterances) into 2 chunks

    ann, info = p2_ledger.run(load_meeting(REPO / "tests/fixtures/toy/TOY01a"), cfg)

    # The retry shows the model its own answer. Chunk 2 sees the item found in chunk 1.
    assert len(requests) == 3
    assert requests[1][1] == {"role": "assistant", "content": "Sorry, I cannot do that."}
    assert "D1 [decision]: The cover gets a stronger clip." in requests[2][0]["content"]
    assert info["failures"] == ["chunk 1, attempt 1: no JSON object found in the output"]

    # D1 is cancelled, so the only predicted decision is D2.
    assert len(ann.decisions) == 1
    assert ann.decisions[0].desc == "The case will be yellow."
    assert ann.decisions[0].evidence == ["TOY01a.A.dialog-act.toy.7"]
    assert info["output_ids"] == {"action_items": [], "decisions": ["D2"], "problems": []}

    # From the predicted item back to the model call that wrote it: D2 -> chunk 2 -> call 3.
    event = info["events"][-1]
    assert event["item"] == "D2"
    assert event["chunk"] == 2
    call = info["usage"][-1]
    assert call["chunk"] == 2
    assert call["attempt"] == 1
    assert call["cache_key"] == "call-3"
