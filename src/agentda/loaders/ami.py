"""AMI loaders.

Expected layout, one folder per meeting (built by ``scripts/prepare_ami.py``):

    <root>/<meeting_id>/dialogueActs.json   transcript (list of dialogue acts)
    <root>/<meeting_id>/abstractive.json    gold items: [{"id", "text", "type"}, ...]
    <root>/<meeting_id>/summlink.json       evidence: [{"abstractive": {...}, "extractive": [dialogue acts]}, ...]

Facts about the data that these loaders rely on (checked over the whole corpus):
- summlink.json omits abstractive sentences that have no links, so items are read from
  abstractive.json and evidence from summlink.json; unlinked items get ``evidence = []``.
- Some items are placeholders meaning "none of this type" (text ``*NA*``, ``NA.``, ``*NA*.``).
  They are not real items and are dropped.
"""

import json
from pathlib import Path
from typing import Any

from agentda.schema import ActionItem, Decision, Meeting, MeetingAnn, Problem, Utterance
from agentda.schema.meeting_ann import ITEM_TYPES

SOURCE = "ami"

# AMI abstractive types we load, and the ones we ignore.
LOADED_TYPES = {"actions", "decisions", "problems"}
SKIPPED_TYPES = {"abstract", "progress"}


def _read_json(path: Path) -> Any:
    """Read a JSON file, with a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"missing AMI file: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _start_time(utterance: Utterance) -> float:
    """Sort key: the utterance start time."""
    return utterance.start_time


def role_name(code: str | None) -> str | None:
    """Full AMI role name for a role code (``PM`` -> ``Project Manager``); ``None`` stays ``None``."""
    if code is None:
        return None
    if code == "PM":
        return "Project Manager"
    elif code == "ME":
        return "Marketing Expert"
    elif code == "UI":
        return "User Interface Designer"
    elif code == "ID":
        return "Industrial Designer"
    raise ValueError(f"unknown AMI role code: {code!r}")


def load_meeting(folder: str | Path) -> Meeting:
    """Load the transcript of one meeting from ``<folder>/dialogueActs.json``.

    ``Meeting.id`` is the folder name; utterances are sorted by start time (stable).
    ``speaker_role`` comes from ``attributes.role`` (missing only in IB4003); AMI has no
    speaker names (``attributes.participant`` is an anonymous code), so ``speaker_name`` stays ``None``.
    """
    folder = Path(folder)
    acts = _read_json(folder / "dialogueActs.json")

    utterances: list[Utterance] = []
    for act in acts:
        utterance = Utterance(
            id=act["id"],
            speaker=act["speaker"],
            start_time=float(act["starttime"]),
            end_time=float(act["endtime"]),
            text=act["text"],
            speaker_role=role_name(act.get("attributes", {}).get("role")),
        )
        utterances.append(utterance)

    utterances.sort(key=_start_time)
    return Meeting(id=folder.name, source=SOURCE, utterances=utterances)


def is_placeholder(text: str) -> bool:
    """True for AMI placeholder items meaning "none" (``*NA*``, ``NA.``, ``*NA*.``)."""
    return text.strip().strip("*.").strip() == "NA"


def _evidence_by_sentence(links: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Map each abstractive sentence ID in summlink to the IDs of its linked dialogue acts."""
    evidence_by_id: dict[str, list[str]] = {}
    for entry in links:
        sentence_id = entry["abstractive"]["id"]
        act_ids: list[str] = []
        for act in entry["extractive"]:
            act_ids.append(act["id"])
        evidence_by_id[sentence_id] = act_ids
    return evidence_by_id


def load_ann_with_counts(folder: str | Path) -> tuple[MeetingAnn, dict[str, int]]:
    """Load gold items of one meeting, plus counts of what was dropped.

    Returns ``(ann, counts)`` where ``counts`` has ``placeholders_dropped`` and ``unlinked_items``.
    """
    folder = Path(folder)
    sentences = _read_json(folder / "abstractive.json")
    links = _read_json(folder / "summlink.json")
    evidence_by_id = _evidence_by_sentence(links)

    ann = MeetingAnn(id=folder.name, source=SOURCE)
    counts = {"placeholders_dropped": 0, "unlinked_items": 0}

    for sentence in sentences:
        ami_type = sentence["type"]
        text = sentence["text"]

        if ami_type in SKIPPED_TYPES:
            continue
        if ami_type not in LOADED_TYPES:
            raise ValueError(f"{folder.name}: unknown abstractive type {ami_type!r} in {sentence['id']}")
        if is_placeholder(text):
            counts["placeholders_dropped"] += 1
            continue

        evidence = evidence_by_id.get(sentence["id"], [])
        if not evidence:
            counts["unlinked_items"] += 1

        if ami_type == "actions":
            ann.action_items.append(ActionItem(desc=text, evidence=evidence))
        elif ami_type == "decisions":
            ann.decisions.append(Decision(desc=text, evidence=evidence))
        elif ami_type == "problems":
            ann.problems.append(Problem(desc=text, evidence=evidence))

    return ann, counts


def load_ann(folder: str | Path) -> MeetingAnn:
    """Load gold items of one meeting (types: actions, decisions, problems; placeholders dropped)."""
    ann, _counts = load_ann_with_counts(folder)
    return ann


def validate_ann(ann: MeetingAnn, meeting: Meeting) -> None:
    """Check that ``ann`` belongs to ``meeting`` and all evidence IDs exist in it.

    Raises ``ValueError`` describing the first problem found.
    """
    if ann.id != meeting.id:
        raise ValueError(f"annotation id {ann.id!r} does not match meeting id {meeting.id!r}")

    known_ids: set[str] = set()
    for utterance in meeting.utterances:
        known_ids.add(utterance.id)

    for item_type in ITEM_TYPES:
        items = getattr(ann, item_type)  # e.g. ann.decisions
        for idx, item in enumerate(items):
            unknown_ids: list[str] = []
            for evidence_id in item.evidence:
                if evidence_id not in known_ids:
                    unknown_ids.append(evidence_id)
            if unknown_ids:
                raise ValueError(f"{ann.id}: {item_type}[{idx}] has evidence IDs not in the meeting: {unknown_ids}")


def load_split(split_file: str | Path, split: str) -> list[str]:
    """Return the meeting IDs of ``split`` (e.g. ``"test"``) from a split JSON file."""
    data = _read_json(Path(split_file))
    if split not in data:
        raise KeyError(f"split {split!r} not in {split_file}")
    return list(data[split])
