"""Meeting transcript models."""

from typing import Any

from pydantic import BaseModel, Field


class Utterance(BaseModel):
    """One dialogue act. ``id`` is the original corpus ID (e.g. ``ES2002a.B.dialog-act.dharshi.12``)."""

    id: str
    speaker: str
    start_time: float
    end_time: float
    text: str  # raw text, including markers such as <disfmarker>, <vocalsound>
    speaker_name: str | None = None  # real name, if the dataset has one (AMI does not)
    speaker_role: str | None = None  # e.g. "Project Manager"


class Meeting(BaseModel):
    """A meeting transcript. ``id`` is the original corpus meeting ID (e.g. ``ES2002a``)."""

    id: str
    source: str
    utterances: list[Utterance]
    metadata: dict[str, Any] = Field(default_factory=dict)
