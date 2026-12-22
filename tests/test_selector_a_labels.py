"""Tests for selector_a labels, split and config, on the hand-made toy meeting in tests/fixtures/toy/TOY01a."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentda.loaders.ami import load_ann, load_meeting
from agentda.schema import MeetingAnn
from agentda.selector_a.config import load_config
from agentda.selector_a.labels import evidence_groups, selector_labels

REPO = Path(__file__).parent.parent
TOY = Path(__file__).parent / "fixtures" / "toy" / "TOY01a"
sys.path.insert(0, str(REPO / "scripts"))
from make_split_selector_a import build_split, check_no_shared_team, team_of  # noqa: E402


def uid(n: int, speaker: str) -> str:
    """Original dialogue-act ID of toy utterance ``n``."""
    return f"TOY01a.{speaker}.dialog-act.toy.{n}"


def test_selector_labels_toy() -> None:
    # Toy evidence (summlink): problem -> 2, 3; decision "clip" -> 3, 4; action -> 8, 9.
    # The "abstract" sentence (2, 6) is not an item; the "yellow case" decision has no links.
    # Union = {2, 3, 4, 8, 9}. Utterances in time order are 1..10 (4 starts at 9.5 s, before 5 at 12.2 s).
    labels = selector_labels(load_meeting(TOY), load_ann(TOY))
    assert labels == [0, 1, 1, 1, 0, 0, 0, 1, 1, 0]


def test_selector_labels_rejects_other_meeting() -> None:
    with pytest.raises(ValueError):
        selector_labels(load_meeting(TOY), MeetingAnn(id="OTHER", source="ami"))


def test_evidence_groups_toy() -> None:
    # One group per linked item, in order action items, decisions, problems; the unlinked decision is skipped.
    groups = evidence_groups(load_ann(TOY))
    assert groups == [[uid(8, "A"), uid(9, "B")], [uid(3, "C"), uid(4, "A")], [uid(2, "B"), uid(3, "C")]]


def test_team_of() -> None:
    assert team_of("ES2002a") == "ES2002"


def make_meeting(root: Path, meeting_id: str, with_summlink: bool = True) -> None:
    """An empty meeting folder with the two files the split needs."""
    folder = root / meeting_id
    folder.mkdir()
    (folder / "dialogueActs.json").write_text("[]")
    if with_summlink:
        (folder / "summlink.json").write_text("[]")


def test_build_split(tmp_path: Path) -> None:
    make_meeting(tmp_path, "ES2002a")  # train
    make_meeting(tmp_path, "ES2003a")  # dev team
    make_meeting(tmp_path, "ES2004b")  # test team (ES2004a is the listed test meeting)
    make_meeting(tmp_path, "IB4001")  # not a scenario meeting
    make_meeting(tmp_path, "TS3012c", with_summlink=False)  # no evidence links
    split = build_split(tmp_path, ["ES2004a"])
    assert split == {"train": ["ES2002a"], "dev": ["ES2003a"], "test": ["ES2004a"]}


def test_check_no_shared_team() -> None:
    check_no_shared_team({"train": ["ES2002a", "ES2002b"], "dev": ["ES2003a"]})
    with pytest.raises(ValueError):
        check_no_shared_team({"train": ["ES2002a"], "dev": ["ES2002b"]})


def test_base_config_loads() -> None:
    cfg = load_config(REPO / "configs" / "base" / "selector_a.yaml")
    assert cfg.window.k == 3
    assert cfg.train.loss == "bce"


def test_config_rejects_unknown_key(tmp_path: Path) -> None:
    text = (REPO / "configs" / "base" / "selector_a.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace("  k: 3", "  k: 3\n  kk: 3"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)
