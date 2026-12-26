"""The operations the writer may return, and how its answer is parsed.

The model never writes the item list. It proposes operations; ``ledger.py`` checks and applies them.
In each operation the evidence and quote come before the description, so the model commits to the
source text before it summarises it.
"""

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

ItemType = Literal["decision", "problem", "action_item"]
OperationName = Literal["new_item", "update", "mention", "cancel", "link"]


class _Operation(BaseModel):
    """Shared settings: surrounding spaces are removed, unknown fields are ignored."""

    model_config = ConfigDict(str_strip_whitespace=True)


class NewItem(_Operation):
    """An item that is not in the ledger yet. ``ref`` lets later operations in the same answer point to it."""

    op: Literal["new_item"]
    type: ItemType
    evidence: list[str]
    quote: str
    desc: str = Field(min_length=1)
    ref: str | None = None


class Update(_Operation):
    """New wording for an item, a new status for a problem, or both."""

    op: Literal["update"]
    item: str
    evidence: list[str]
    quote: str
    desc: str | None = Field(default=None, min_length=1)
    status: Literal["open", "resolved"] | None = None


class Mention(_Operation):
    """An item that is repeated or recapped: more evidence, no new item."""

    op: Literal["mention"]
    item: str
    evidence: list[str]
    quote: str


class Cancel(_Operation):
    """An item that was reversed, withdrawn, or finished during the meeting."""

    op: Literal["cancel"]
    item: str
    evidence: list[str]
    quote: str
    reason: Literal["reversed", "withdrawn", "done_in_meeting"]


class Link(_Operation):
    """A relation between two items: a decision resolves a problem, an action item comes from a decision."""

    op: Literal["link"]
    source: str
    kind: Literal["resolves", "from"]
    target: str


Operation = Annotated[NewItem | Update | Mention | Cancel | Link, Field(discriminator="op")]

_OPERATION_ADAPTER: TypeAdapter[Operation] = TypeAdapter(Operation)


class MalformedOperation(BaseModel):
    """One entry of the answer that does not match any operation. Logged, never applied."""

    raw: Any
    error: str


def _first_error(error: ValidationError) -> str:
    """The first validation error as ``new_item: desc: message``."""
    first = error.errors()[0]

    location = ""
    for part in first["loc"]:
        location += f"{part}: "

    return location + first["msg"]


def parse_operations(text: str) -> tuple[list[Operation], list[MalformedOperation]]:
    """Parse the model's answer ``{"operations": [...]}``.

    Text around the JSON object (code fences, comments) is ignored. Each entry is validated on its
    own, so one malformed operation does not cost the rest of the answer.
    Raises ``ValueError`` if there is no JSON object with an ``operations`` list.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in the output")

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {error}") from error

    entries = data.get("operations")
    if not isinstance(entries, list):
        raise ValueError('the JSON object has no "operations" list')

    operations: list[Operation] = []
    malformed: list[MalformedOperation] = []

    for entry in entries:
        try:
            operation = _OPERATION_ADAPTER.validate_python(entry)
            operations.append(operation)
        except ValidationError as error:
            malformed.append(MalformedOperation(raw=entry, error=_first_error(error)))

    return operations, malformed
