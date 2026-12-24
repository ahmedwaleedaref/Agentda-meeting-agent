"""The ledger: current items, links between them, and a log of every proposed operation.

Code owns the ledger. An operation is checked first and changes the ledger only if every check
passes; otherwise it is logged with a reason and skipped. Nothing is ever deleted: cancelled items
stay in the ledger and only leave the final output.

Utterances are referred to by short ID (``u12``), items by an ID that code assigns (``D1``, ``P1``, ``A1``).
"""

import re
from typing import Any, Literal

from pydantic import BaseModel

from agentda.ledger.operations import (
    Cancel,
    ItemType,
    Link,
    MalformedOperation,
    Mention,
    NewItem,
    Operation,
    OperationName,
    Update,
)
from agentda.pipelines.chunks import Chunk
from agentda.schema import ActionItem, Decision, Meeting, MeetingAnn, Problem

Status = Literal["open", "resolved", "cancelled"]
RejectReason = Literal[
    "malformed",  # does not match any operation
    "disabled",  # operation switched off in the config
    "unknown_item",  # item ID is not in the ledger
    "cancelled_item",  # a cancelled item accepts no further operation
    "no_valid_evidence",  # no cited utterance is in this chunk
    "quote_not_found",  # quote is neither in the cited utterances nor close to them
    "no_change",  # update without a description or status, or a link that already exists
    "not_allowed",  # status or link that does not fit the item types
]

# Hesitations the model tends to leave out of its quotes.
FILLERS = {"uh", "um", "mm", "hmm", "er", "erm"}

# A quote may lie this many utterances before or after a cited one, and may run over this many utterances.
QUOTE_DISTANCE = 5
QUOTE_SPAN = 3


class RejectedOperation(Exception):
    """An operation failed a check. ``reason`` is the category that is counted, ``detail`` explains the case."""

    def __init__(self, reason: RejectReason, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class LedgerItem(BaseModel):
    """One item and its current state. ``evidence`` holds short utterance IDs, in the order they were added."""

    id: str
    type: ItemType
    desc: str
    evidence: list[str]
    status: Status = "open"
    first_chunk: int


class Change(BaseModel):
    """One field of one item that code changed while applying an operation."""

    item: str
    field: Literal["desc", "status", "evidence"]
    before: str | list[str]
    after: str | list[str]


class LedgerEvent(BaseModel):
    """One proposed operation and what happened to it. The list of events is the ledger's full history."""

    chunk: int
    operation: Any  # the operation as the model wrote it
    item: str | None = None  # the item it created or changed
    changes: list[Change] = []  # what it changed in items that already existed
    evidence_from_quote: list[str] = []  # utterances the model quoted but did not cite, added by the quote check
    rejected: RejectReason | None = None  # None = applied
    detail: str | None = None


# --- quotes ---------------------------------------------------------------------------------------


def normalise(text: str) -> str:
    """Lower-case words separated by single spaces, without markers (``<vocalsound>``), punctuation and fillers."""
    text = text.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"['_]", "", text)  # "it's" -> "its", AMI's "d_v_d_" -> "dvd"

    words: list[str] = []
    for word in re.findall(r"\w+", text):
        if word not in FILLERS:
            words.append(word)

    return " ".join(words)


def quote_matches(quote: str, texts: list[str]) -> bool:
    """True if the quote's words appear, in order and without gaps, in the utterances read one after another."""
    quote_words = normalise(quote)
    source_words = normalise(" ".join(texts))

    if quote_words == "":
        return False

    # The spaces make sure that only whole words match: "strong" is not in "stronger".
    return f" {quote_words} " in f" {source_words} "


def find_quote_nearby(quote: str, evidence: list[str], texts: dict[str, str]) -> list[str]:
    """IDs of the utterances near ``evidence`` that contain the quote, or an empty list.

    Models often quote the statement but cite only the "yeah" that follows it. The shortest run of
    utterances that contains the quote is returned.
    """
    short_ids = list(texts)

    for span in range(1, QUOTE_SPAN + 1):
        for cited in evidence:
            position = short_ids.index(cited)
            first_start = max(0, position - QUOTE_DISTANCE)
            last_start = position + QUOTE_DISTANCE

            for start in range(first_start, last_start + 1):
                window = short_ids[start : start + span]

                window_texts: list[str] = []
                for short_id in window:
                    window_texts.append(texts[short_id])

                if quote_matches(quote, window_texts):
                    return window

    return []


# --- the ledger -----------------------------------------------------------------------------------


class Ledger:
    """Items found so far. ``apply_answer`` is the only method that changes it."""

    def __init__(self, enabled: set[OperationName], check_quotes: bool) -> None:
        self.enabled = enabled
        self.check_quotes = check_quotes

        self.items: dict[str, LedgerItem] = {}
        self.links: list[Link] = []
        self.events: list[LedgerEvent] = []
        self.n_invalid_ids = 0

    def apply_answer(self, operations: list[Operation], malformed: list[MalformedOperation], chunk: Chunk) -> None:
        """Check and apply one answer's operations in order, logging each one."""
        for entry in malformed:
            event = LedgerEvent(chunk=chunk.number, operation=entry.raw)
            event.rejected = "malformed"
            event.detail = entry.error
            self.events.append(event)

        refs: dict[str, str] = {}  # names the model gave to new items in this answer -> item ID

        for operation in operations:
            event = LedgerEvent(chunk=chunk.number, operation=operation.model_dump(exclude_none=True))

            try:
                event.item = self._apply(operation, chunk, refs, event)
            except RejectedOperation as rejection:
                event.rejected = rejection.reason
                event.detail = rejection.detail

            self.events.append(event)

    def output_items(self) -> list[LedgerItem]:
        """The items that belong in the final output: all except the cancelled ones."""
        items: list[LedgerItem] = []
        for item in self.items.values():
            if item.status != "cancelled":
                items.append(item)
        return items

    def to_ann(self, meeting: Meeting) -> MeetingAnn:
        """The output items as a ``MeetingAnn``. Evidence still holds short IDs."""
        ann = MeetingAnn(id=meeting.id, source=meeting.source)

        for item in self.output_items():
            if item.type == "decision":
                ann.decisions.append(Decision(desc=item.desc, evidence=item.evidence))
            elif item.type == "problem":
                ann.problems.append(Problem(desc=item.desc, evidence=item.evidence))
            elif item.type == "action_item":
                ann.action_items.append(ActionItem(desc=item.desc, evidence=item.evidence))

        return ann

    def output_ids(self) -> dict[str, list[str]]:
        """The ledger ID of every item in ``to_ann``, per type and in the same order.

        A prediction has no item IDs. ``output_ids["decisions"][5]`` names the ledger item behind
        ``ann.decisions[5]``, so a scored item can be traced back to its operations.
        """
        ids: dict[str, list[str]] = {"action_items": [], "decisions": [], "problems": []}

        for item in self.output_items():
            if item.type == "decision":
                ids["decisions"].append(item.id)
            elif item.type == "problem":
                ids["problems"].append(item.id)
            elif item.type == "action_item":
                ids["action_items"].append(item.id)

        return ids

    # --- applying one operation -------------------------------------------------------------------

    def _apply(self, operation: Operation, chunk: Chunk, refs: dict[str, str], event: LedgerEvent) -> str:
        """Apply one operation and return the ID of the item it created or changed.

        Every check comes before the first change, so a rejected operation leaves the ledger untouched.
        """
        if operation.op not in self.enabled:
            raise RejectedOperation("disabled", f"{operation.op} is switched off")

        if isinstance(operation, NewItem):
            return self._add_item(operation, chunk, refs, event)
        elif isinstance(operation, Update):
            return self._update_item(operation, chunk, refs, event)
        elif isinstance(operation, Mention):
            return self._mention_item(operation, chunk, refs, event)
        elif isinstance(operation, Cancel):
            return self._cancel_item(operation, chunk, refs, event)
        else:
            return self._add_link(operation, refs, event)

    def _add_item(self, operation: NewItem, chunk: Chunk, refs: dict[str, str], event: LedgerEvent) -> str:
        """Create an item with the next free ID of its type."""
        evidence = self._check_evidence(operation, chunk, event)

        item = LedgerItem(
            id=self._next_id(operation.type),
            type=operation.type,
            desc=operation.desc,
            evidence=evidence,
            first_chunk=chunk.number,
        )
        self.items[item.id] = item

        if operation.ref:
            refs[operation.ref] = item.id
        return item.id

    def _update_item(self, operation: Update, chunk: Chunk, refs: dict[str, str], event: LedgerEvent) -> str:
        """Change an item's description, its status, or both."""
        item = self._find_item(operation.item, refs)
        self._check_update(operation, item)
        evidence = self._check_evidence(operation, chunk, event)

        if operation.desc is not None:
            self._change_desc(item, operation.desc, event)
        if operation.status is not None:
            self._change_status(item, operation.status, event)
        self._add_evidence(item, evidence, event)
        return item.id

    def _mention_item(self, operation: Mention, chunk: Chunk, refs: dict[str, str], event: LedgerEvent) -> str:
        """Add evidence to an item that was repeated."""
        item = self._find_item(operation.item, refs)
        evidence = self._check_evidence(operation, chunk, event)

        self._add_evidence(item, evidence, event)
        return item.id

    def _cancel_item(self, operation: Cancel, chunk: Chunk, refs: dict[str, str], event: LedgerEvent) -> str:
        """Mark an item as cancelled. It stays in the ledger but leaves the output."""
        item = self._find_item(operation.item, refs)
        evidence = self._check_evidence(operation, chunk, event)

        self._change_status(item, "cancelled", event)
        self._add_evidence(item, evidence, event)
        return item.id

    def _add_link(self, operation: Link, refs: dict[str, str], event: LedgerEvent) -> str:
        """Link two items. A decision that resolves a problem also marks the problem as resolved."""
        source = self._find_item(operation.source, refs)
        target = self._find_item(operation.target, refs)
        self._check_link(operation.kind, source, target)

        link = Link(op="link", source=source.id, kind=operation.kind, target=target.id)
        if link in self.links:
            raise RejectedOperation("no_change", f"{source.id} {operation.kind} {target.id} already exists")

        self.links.append(link)
        if operation.kind == "resolves":
            self._change_status(target, "resolved", event)
        return source.id

    def _next_id(self, item_type: ItemType) -> str:
        """``D1``, ``D2``, … for decisions, ``P…`` for problems, ``A…`` for action items."""
        number = 1
        for item in self.items.values():
            if item.type == item_type:
                number += 1

        if item_type == "decision":
            return f"D{number}"
        elif item_type == "problem":
            return f"P{number}"
        else:
            return f"A{number}"

    # --- changing one field, and logging the change -----------------------------------------------

    def _change_desc(self, item: LedgerItem, desc: str, event: LedgerEvent) -> None:
        """Replace the description, if it is different."""
        if desc == item.desc:
            return
        event.changes.append(Change(item=item.id, field="desc", before=item.desc, after=desc))
        item.desc = desc

    def _change_status(self, item: LedgerItem, status: Status, event: LedgerEvent) -> None:
        """Replace the status, if it is different."""
        if status == item.status:
            return
        event.changes.append(Change(item=item.id, field="status", before=item.status, after=status))
        item.status = status

    def _add_evidence(self, item: LedgerItem, evidence: list[str], event: LedgerEvent) -> None:
        """Add the utterances that the item does not have yet."""
        before = list(item.evidence)
        for short_id in evidence:
            if short_id not in item.evidence:
                item.evidence.append(short_id)

        if item.evidence != before:
            event.changes.append(Change(item=item.id, field="evidence", before=before, after=list(item.evidence)))

    # --- checks -----------------------------------------------------------------------------------

    def _find_item(self, name: str, refs: dict[str, str]) -> LedgerItem:
        """The item with this ID, or with this ``ref`` from the same answer. It must not be cancelled."""
        item_id = refs.get(name, name)
        item = self.items.get(item_id)

        if item is None:
            raise RejectedOperation("unknown_item", f"no item {name!r} in the ledger")
        if item.status == "cancelled":
            raise RejectedOperation("cancelled_item", f"{item.id} is cancelled")
        return item

    def _check_update(self, operation: Update, item: LedgerItem) -> None:
        """An update names a description or a status, and only problems have a status the model may set.

        Repeating the current wording is fine: like a mention, it still adds evidence.
        """
        if operation.status is not None and item.type != "problem":
            raise RejectedOperation("not_allowed", f"a {item.type} has no status to update")
        if operation.desc is None and operation.status is None:
            raise RejectedOperation("no_change", f"update of {item.id} has neither desc nor status")

    def _check_link(self, kind: str, source: LedgerItem, target: LedgerItem) -> None:
        """Only two links exist: a decision resolves a problem, and an action item comes from a decision."""
        if kind == "resolves" and source.type == "decision" and target.type == "problem":
            return
        if kind == "from" and source.type == "action_item" and target.type == "decision":
            return
        raise RejectedOperation("not_allowed", f"{source.type} {kind} {target.type}")

    def _check_evidence(
        self, operation: NewItem | Update | Mention | Cancel, chunk: Chunk, event: LedgerEvent
    ) -> list[str]:
        """Return the cited IDs that are in this chunk; the others are dropped and counted.

        Rejects the operation if no valid ID is left, or if ``check_quotes`` is on and the quote is not found.
        """
        evidence: list[str] = []
        for short_id in operation.evidence:
            if short_id not in chunk.texts:
                self.n_invalid_ids += 1
            elif short_id not in evidence:
                evidence.append(short_id)

        if not evidence:
            raise RejectedOperation("no_valid_evidence", f"none of {operation.evidence} is in chunk {chunk.number}")

        if self.check_quotes:
            missing = self._check_quote(operation.quote, evidence, chunk)
            event.evidence_from_quote = missing
            evidence.extend(missing)

        return evidence

    def _check_quote(self, quote: str, evidence: list[str], chunk: Chunk) -> list[str]:
        """Find the quote in the cited utterances or close to them.

        Returns the utterances that contain the quote but were not cited. A quote that is found nowhere
        was probably invented, so the operation is rejected.
        """
        cited_texts: list[str] = []
        for short_id, text in chunk.texts.items():  # transcript order, whatever order the model used
            if short_id in evidence:
                cited_texts.append(text)

        if quote_matches(quote, cited_texts):
            return []

        quoted = find_quote_nearby(quote, evidence, chunk.texts)
        if not quoted:
            raise RejectedOperation("quote_not_found", f"{quote!r} is not in or near {evidence}")

        missing: list[str] = []
        for short_id in quoted:
            if short_id not in evidence:
                missing.append(short_id)
        return missing
