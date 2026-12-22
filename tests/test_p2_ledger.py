"""Tests for chunking, prompt building and the ledger configs (no network)."""

from pathlib import Path

import pytest

from agentda.ledger.config import LedgerConfig
from agentda.ledger.ledger import Ledger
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
