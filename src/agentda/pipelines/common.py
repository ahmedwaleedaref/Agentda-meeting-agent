"""Helpers shared by pipelines: transcript rendering, output parsing, ID mapping.

Short IDs (``u1`` ... ``uN``) exist only inside prompts. Everything outside prompts uses the
original utterance IDs.
"""

from typing import Any

from agentda.schema import Meeting, MeetingAnn


def render_transcript(meeting: Meeting) -> tuple[str, dict[str, str]]:
    """Render one line per utterance as ``u{n} [speaker]: text``, in transcript order.

    Returns ``(text, id_map)`` where ``id_map`` maps ``u{n}`` -> original utterance ID.
    """
    raise NotImplementedError


def parse_output(text: str) -> dict[str, Any]:
    """Parse the model's JSON answer (code fences stripped) and validate it with Pydantic.

    Returns a dict with ``action_items``, ``decisions`` and ``problems``.
    Raises ``ValueError`` if the text is not valid JSON or does not match the schema.
    """
    raise NotImplementedError


def map_ids_back(ann: MeetingAnn, id_map: dict[str, str]) -> tuple[MeetingAnn, int]:
    """Replace short IDs in evidence with original IDs.

    IDs not in ``id_map`` (hallucinated evidence) are dropped. Returns ``(ann, n_invalid)``.
    """
    raise NotImplementedError
