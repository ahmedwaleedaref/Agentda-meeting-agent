"""The ledger as text, the way the model sees it at the top of each chunk's prompt."""

from agentda.ledger.ledger import Ledger, LedgerItem
from agentda.ledger.operations import Link

EMPTY_LEDGER = "(empty: no items yet)"


def _item_line(item: LedgerItem, links: list[Link]) -> str:
    """``P1 [problem, resolved by D2]: The cover falls off.``"""
    label = item.type.replace("_", " ")

    if item.status == "cancelled":
        label += ", cancelled"

    elif item.type == "problem":
        label += f", {item.status}"
        for link in links:
            if link.kind == "resolves" and link.target == item.id:
                label += f" by {link.source}"

    elif item.type == "action_item":
        for link in links:
            if link.kind == "from" and link.source == item.id:
                label += f", from {link.target}"

    return f"{item.id} [{label}]: {item.desc}"


def render_view(ledger: Ledger) -> str:
    """One line per item, in the order they were found. Nothing is left out, not even cancelled items."""
    if not ledger.items:
        return EMPTY_LEDGER

    lines: list[str] = []
    for item in ledger.items.values():
        lines.append(_item_line(item, ledger.links))
    return "\n".join(lines)
