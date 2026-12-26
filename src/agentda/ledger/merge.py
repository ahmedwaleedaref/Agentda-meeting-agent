"""Merge items that were written twice, after the last chunk (pre-evidence dedup).

Chunks written on their own cannot know that an item is already recorded, so a recap becomes a second
item. Two items of the same type are the same if each description entails the other: the bidirectional
entailment clustering of Kuhn, Gal and Farquhar, "Semantic Uncertainty", ICLR 2023 (arXiv 2302.09664).
"""

from itertools import combinations

from pydantic import BaseModel

from agentda.ledger.entailment import entailment_labels
from agentda.ledger.ledger import LedgerItem
from agentda.ledger.quotes import normalise
from agentda.schema import Meeting


class ComparedPair(BaseModel):
    """Two items, by ID, and what the entailment model says in each direction."""

    first: str
    second: str
    first_to_second: str
    second_to_first: str

    def is_same_item(self) -> bool:
        """Each description entails the other."""
        return self.first_to_second == "entailment" and self.second_to_first == "entailment"

    def is_one_way(self) -> bool:
        """Only one description entails the other: often the same item with more detail. Logged, not merged."""
        return not self.is_same_item() and "entailment" in (self.first_to_second, self.second_to_first)


def find_owner_words(meeting: Meeting) -> set[str]:
    """The words of every speaker's name and role, which tell the owners of action items apart."""
    words: set[str] = set()
    for utterance in meeting.utterances:
        words.update(normalise(f"{utterance.speaker_name or ''} {utterance.speaker_role or ''}").split())
    return words


def can_be_same(first: LedgerItem, second: LedgerItem, owner_words: set[str]) -> bool:
    """False for items that are never merged: different types, cancelled, or action items of different people."""
    if first.type != second.type or "cancelled" in (first.status, second.status):
        return False
    if first.type != "action_item":
        return True
    differing = set(normalise(first.desc).split()) ^ set(normalise(second.desc).split())
    return not differing & owner_words


def compare_items(items: list[LedgerItem], owner_words: set[str], model_name: str) -> list[ComparedPair]:
    """Label every pair of items that could be the same, in both directions."""
    candidates: list[tuple[LedgerItem, LedgerItem]] = []
    sentences: list[tuple[str, str]] = []
    for first, second in combinations(items, 2):
        if can_be_same(first, second, owner_words):
            candidates.append((first, second))
            sentences.append((first.desc, second.desc))
            sentences.append((second.desc, first.desc))
    labels = entailment_labels(sentences, model_name)

    pairs: list[ComparedPair] = []
    for number, (first, second) in enumerate(candidates):
        pairs.append(
            ComparedPair(
                first=first.id,
                second=second.id,
                first_to_second=labels[2 * number],
                second_to_first=labels[2 * number + 1],
            )
        )
    return pairs


def merge_duplicates(items: list[LedgerItem], owner_words: set[str], model_name: str) -> list[ComparedPair]:
    """Merge every duplicate into the earliest item it repeats. Changes the items in place.

    The earliest item keeps its ID and description and gains the duplicate's evidence. The duplicate is
    not deleted: ``merged_into`` names the item that replaces it. Returns the pairs in which at least one
    description entails the other, for ``pred_info``.
    """
    by_id: dict[str, LedgerItem] = {}
    for item in items:
        by_id[item.id] = item

    logged: list[ComparedPair] = []
    for pair in compare_items(items, owner_words, model_name):  # in item order, so the earliest original wins
        if pair.is_one_way():
            logged.append(pair)
        if not pair.is_same_item():
            continue
        logged.append(pair)
        original = by_id[pair.first]
        duplicate = by_id[pair.second]
        if original.merged_into is not None or duplicate.merged_into is not None:
            continue  # like the paper, compare only with the first item of each group
        duplicate.merged_into = original.id
        for short_id in duplicate.evidence:
            if short_id not in original.evidence:
                original.evidence.append(short_id)
    return logged
