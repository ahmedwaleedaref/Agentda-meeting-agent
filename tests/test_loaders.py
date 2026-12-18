"""Tests for the AMI loaders, on the hand-made toy meeting in tests/fixtures/toy/TOY01a."""

import json
import shutil
from pathlib import Path

import pytest

from agentda.loaders.ami import (
    is_placeholder,
    load_ann,
    load_ann_with_counts,
    load_meeting,
    load_split,
    role_name,
    validate_ann,
)
from agentda.schema.meeting_ann import Item

TOY = Path(__file__).parent / "fixtures" / "toy" / "TOY01a"
REPO = Path(__file__).parent.parent


def uid(n: int, speaker: str) -> str:
    """Original dialogue-act ID of toy utterance ``n``."""
    return f"TOY01a.{speaker}.dialog-act.toy.{n}"


def descs(items: list[Item]) -> list[str]:
    """The ``desc`` of each item, in order."""
    result: list[str] = []
    for item in items:
        result.append(item.desc)
    return result


@pytest.fixture
def toy_copy(tmp_path: Path) -> Path:
    """A writable copy of the toy meeting folder."""
    dst = tmp_path / "TOY01a"
    shutil.copytree(TOY, dst)
    return dst


# --- load_meeting ---------------------------------------------------------------------------------


def test_meeting_ids_come_from_folder_and_corpus() -> None:
    meeting = load_meeting(TOY)
    assert meeting.id == "TOY01a"
    assert meeting.source == "ami"
    assert len(meeting.utterances) == 10
    assert meeting.utterances[0].id == uid(1, "A")  # original AMI ID, unchanged


def test_meeting_utterances_sorted_by_start_time() -> None:
    # In the file, act 5 (start 12.2) is written before act 4 (start 9.5).
    meeting = load_meeting(TOY)
    starts: list[float] = []
    for utterance in meeting.utterances:
        starts.append(utterance.start_time)
    assert starts == sorted(starts)
    assert meeting.utterances[3].id == uid(4, "A")
    assert meeting.utterances[4].id == uid(5, "B")


def test_meeting_keeps_raw_text_and_parses_times() -> None:
    utt = load_meeting(TOY).utterances[2]
    assert utt.text == "Um <disfmarker> we could add a stronger clip ."
    assert (utt.speaker, utt.start_time, utt.end_time) == ("C", 6.2, 9.0)


def test_meeting_loads_full_role_and_no_name() -> None:
    utterances = load_meeting(TOY).utterances
    # toy roles: A = PM, B = ID, C = ME
    assert (utterances[0].speaker, utterances[0].speaker_role) == ("A", "Project Manager")
    assert (utterances[1].speaker, utterances[1].speaker_role) == ("B", "Industrial Designer")
    assert (utterances[2].speaker, utterances[2].speaker_role) == ("C", "Marketing Expert")
    assert utterances[0].speaker_name is None


def test_role_name_unknown_code_raises() -> None:
    assert role_name(None) is None
    with pytest.raises(ValueError, match="unknown AMI role code"):
        role_name("XX")


# --- load_ann -------------------------------------------------------------------------------------


def test_ann_type_mapping_and_evidence() -> None:
    ann = load_ann(TOY)
    assert ann.id == "TOY01a"
    # "abstract" sentence s.1 is skipped.
    assert descs(ann.action_items) == ["Bob will send the new drawings by Friday."]
    assert descs(ann.decisions) == [
        "The remote will use a stronger clip for the battery cover.",
        "The case will be yellow.",
    ]
    assert descs(ann.problems) == ["The battery cover falls off during testing."]
    assert ann.action_items[0].evidence == [uid(8, "A"), uid(9, "B")]
    assert ann.problems[0].evidence == [uid(2, "B"), uid(3, "C")]


def test_ann_unlinked_item_has_empty_evidence() -> None:
    # s.4 is in abstractive.json but not in summlink.json.
    ann, counts = load_ann_with_counts(TOY)
    assert ann.decisions[1].evidence == []
    assert counts == {"placeholders_dropped": 0, "unlinked_items": 1}


def test_ann_one_act_can_support_several_items() -> None:
    ann = load_ann(TOY)
    assert uid(3, "C") in ann.problems[0].evidence
    assert uid(3, "C") in ann.decisions[0].evidence


@pytest.mark.parametrize("text", ["*NA*", "NA.", "*NA*.", " *NA* "])
def test_placeholder_texts(text: str) -> None:
    assert is_placeholder(text)


@pytest.mark.parametrize("text", ["NA is not a placeholder here.", "No action items.", "Use an NA plug."])
def test_real_texts_are_not_placeholders(text: str) -> None:
    assert not is_placeholder(text)


def test_ann_drops_placeholders(toy_copy: Path) -> None:
    path = toy_copy / "abstractive.json"
    sentences = json.loads(path.read_text())
    sentences.append({"id": "TOY01a.toy.s.6", "text": "*NA*", "type": "problems"})
    path.write_text(json.dumps(sentences))

    ann, counts = load_ann_with_counts(toy_copy)
    assert len(ann.problems) == 1  # only the real problem
    assert counts["placeholders_dropped"] == 1


def test_ann_unknown_type_raises(toy_copy: Path) -> None:
    path = toy_copy / "abstractive.json"
    sentences = json.loads(path.read_text())
    sentences.append({"id": "TOY01a.toy.s.6", "text": "Something.", "type": "risks"})
    path.write_text(json.dumps(sentences))
    with pytest.raises(ValueError, match="unknown abstractive type 'risks'"):
        load_ann(toy_copy)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="summlink.json"):
        (tmp_path / "X").mkdir()
        (tmp_path / "X" / "abstractive.json").write_text("[]")
        load_ann(tmp_path / "X")


# --- validate_ann ---------------------------------------------------------------------------------


def test_validate_accepts_toy() -> None:
    validate_ann(load_ann(TOY), load_meeting(TOY))


def test_validate_wrong_meeting_id() -> None:
    ann = load_ann(TOY)
    ann.id = "ES2002a"
    with pytest.raises(ValueError, match="does not match meeting id"):
        validate_ann(ann, load_meeting(TOY))


def test_validate_unknown_evidence_id() -> None:
    ann = load_ann(TOY)
    ann.decisions[0].evidence.append("TOY01a.A.dialog-act.toy.999")
    with pytest.raises(ValueError, match=r"decisions\[0\].*toy\.999"):
        validate_ann(ann, load_meeting(TOY))


# --- splits ---------------------------------------------------------------------------------------


def test_ami_test_split() -> None:
    test_ids = load_split(REPO / "splits" / "ami.json", "test")
    # 5 annotated test series x 4 sessions (a-d) = 20 meetings; EN2002 has no gold annotations.
    assert len(test_ids) == 20
    assert len(set(test_ids)) == 20
    series: set[str] = set()
    for meeting_id in test_ids:
        series.add(meeting_id[:6])  # "ES2004a" -> "ES2004"
    assert series == {"ES2004", "ES2014", "IS1009", "TS3003", "TS3007"}


def test_ami_dev_split() -> None:
    dev_ids = load_split(REPO / "splits" / "ami.json", "dev")
    test_ids = load_split(REPO / "splits" / "ami.json", "test")
    # 5 official dev scenario series x 4 sessions (a-d) = 20 meetings, split by team.
    assert len(dev_ids) == 20
    assert len(set(dev_ids)) == 20
    dev_series: set[str] = set()
    for meeting_id in dev_ids:
        dev_series.add(meeting_id[:6])
    assert dev_series == {"ES2003", "ES2011", "IS1008", "TS3004", "TS3006"}
    test_series: set[str] = set()
    for meeting_id in test_ids:
        test_series.add(meeting_id[:6])
    assert dev_series.isdisjoint(test_series)


def test_pilot_meetings_are_in_dev() -> None:
    dev_ids = load_split(REPO / "splits" / "ami.json", "dev")
    pilot_ids = load_split(REPO / "splits" / "ami.json", "pilot")
    for meeting_id in pilot_ids:
        assert meeting_id in dev_ids


def test_unknown_split_raises() -> None:
    with pytest.raises(KeyError, match="validation"):
        load_split(REPO / "splits" / "ami.json", "validation")
