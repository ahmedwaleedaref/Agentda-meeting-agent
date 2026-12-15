"""Helpers shared by pipelines: transcript rendering, output parsing, ID mapping.

Short IDs (``u1`` ... ``uN``) exist only inside prompts. Everything outside prompts uses the
original utterance IDs.
"""

import json
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agentda.schema import ActionItem, Decision, Meeting, MeetingAnn, Problem, Utterance


class ModelOutput(BaseModel):
    """The JSON object the model must return. A missing type means "none of this type"."""

    action_items: list[ActionItem] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    problems: list[Problem] = Field(default_factory=list)


def format_time(seconds: float) -> str:
    """Seconds -> ``MM:SS`` (minutes go past 59 for long meetings, e.g. ``75:02``)."""
    total = int(seconds)
    minutes = total // 60
    rest = total % 60
    return f"{minutes:02d}:{rest:02d}"


def speaker_label(utterance: Utterance, speaker_info: bool) -> str:
    """``B`` by default; with ``speaker_info``: name (or the speaker letter if there is no name) and role."""
    if not speaker_info:
        return utterance.speaker
    label = utterance.speaker
    if utterance.speaker_name is not None:
        label = utterance.speaker_name
    if utterance.speaker_role is not None:
        label = f"{label}, {utterance.speaker_role}"
    return label


def render_transcript(
    meeting: Meeting, speaker_info: bool = False, show_time: bool = False
) -> tuple[str, dict[str, str]]:
    """Render one line per utterance, in transcript order.

    Default ``u12 [B]: text``; with ``show_time`` ``u12 [02:13] [B]: text``; with ``speaker_info``
    ``u12 [B, Project Manager]: text`` (or ``[Ahmed, Project Manager]`` if names exist).
    Returns ``(text, id_map)`` where ``id_map`` maps ``u{n}`` -> original utterance ID.
    The utterance text is kept exactly as in the data (AMI markers like ``<vocalsound>`` included).
    """
    lines: list[str] = []
    id_map: dict[str, str] = {}
    for number, utterance in enumerate(meeting.utterances, start=1):
        short_id = f"u{number}"
        id_map[short_id] = utterance.id
        prefix = short_id
        if show_time:
            prefix = f"{prefix} [{format_time(utterance.start_time)}]"
        label = speaker_label(utterance, speaker_info)
        lines.append(f"{prefix} [{label}]: {utterance.text}")
    return "\n".join(lines), id_map


def parse_output(text: str) -> dict[str, Any]:
    """Parse the model's JSON answer and validate it with Pydantic.

    Everything before the first ``{`` and after the last ``}`` is ignored, which removes code
    fences and any text around the JSON. Returns a dict with ``action_items``, ``decisions``
    and ``problems``. Raises ``ValueError`` if the text is not valid JSON or does not match the schema.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in the output")

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {error}") from error

    try:
        output = ModelOutput.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"JSON does not match the schema: {error}") from error

    return output.model_dump()


def _map_evidence(evidence: list[str], id_map: dict[str, str]) -> tuple[list[str], int]:
    """Map short IDs to original IDs, keeping order and dropping duplicates. Returns ``(ids, n_invalid)``."""
    mapped: list[str] = []
    n_invalid = 0
    for short_id in evidence:
        if short_id not in id_map:
            n_invalid += 1
            continue
        original_id = id_map[short_id]
        if original_id not in mapped:
            mapped.append(original_id)
    return mapped, n_invalid


def _map_items(items: list[Any], id_map: dict[str, str]) -> tuple[list[Any], int]:
    """Return copies of ``items`` with mapped evidence, and the number of invalid IDs dropped."""
    mapped_items: list[Any] = []
    n_invalid = 0
    for item in items:
        evidence, item_invalid = _map_evidence(item.evidence, id_map)
        n_invalid += item_invalid
        mapped_items.append(item.model_copy(update={"evidence": evidence}))
    return mapped_items, n_invalid


def map_ids_back(ann: MeetingAnn, id_map: dict[str, str]) -> tuple[MeetingAnn, int]:
    """Replace short IDs in evidence with original IDs.

    IDs not in ``id_map`` (hallucinated evidence) are dropped. Returns ``(ann, n_invalid)``.
    """
    action_items, invalid_actions = _map_items(ann.action_items, id_map)
    decisions, invalid_decisions = _map_items(ann.decisions, id_map)
    problems, invalid_problems = _map_items(ann.problems, id_map)

    mapped = ann.model_copy(update={"action_items": action_items, "decisions": decisions, "problems": problems})
    n_invalid = invalid_actions + invalid_decisions + invalid_problems
    return mapped, n_invalid
