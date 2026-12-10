"""Standard pipeline: one zero-shot LLM call over the whole meeting.

render transcript -> fill prompt -> chat -> parse (retry once on failure) -> map IDs back.
"""

from typing import Any

from agentda.runs import RunConfig
from agentda.schema import Meeting, MeetingAnn


def build_prompt(template: str, transcript: str) -> str:
    """Fill the ``{transcript}`` placeholder of the prompt template."""
    raise NotImplementedError


def run(meeting: Meeting, cfg: RunConfig) -> tuple[MeetingAnn, dict[str, Any]]:
    """Extract items from one meeting.

    Never raises on bad model output: after one retry it returns an empty ``MeetingAnn`` and
    records the failure in ``info``. Returns ``(ann, info)``; ``info`` has ``failures``
    (list of error messages), ``n_invalid_ids`` and ``usage`` (one entry per LLM call).
    ``ann.id`` is always ``meeting.id``.
    """
    raise NotImplementedError
