"""Meeting annotation models (gold or predicted).

New fields must be added as optional fields with defaults so existing files keep loading.
"""

from pydantic import BaseModel, Field


class ActionItem(BaseModel):
    """A task someone is expected to do. ``evidence`` holds utterance IDs."""

    desc: str
    evidence: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    """Something the group agreed on. ``evidence`` holds utterance IDs."""

    desc: str
    evidence: list[str] = Field(default_factory=list)


class Problem(BaseModel):
    """An issue or difficulty raised in the meeting. ``evidence`` holds utterance IDs."""

    desc: str
    evidence: list[str] = Field(default_factory=list)


class MeetingAnn(BaseModel):
    """All items for one meeting. ``id`` must equal the ``Meeting.id`` it describes."""

    id: str
    source: str
    schema_version: str = "0.1"
    action_items: list[ActionItem] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    problems: list[Problem] = Field(default_factory=list)


# Item types known to v0, as MeetingAnn field names.
ITEM_TYPES: tuple[str, ...] = ("action_items", "decisions", "problems")

# Any item of a known type.
Item = ActionItem | Decision | Problem
