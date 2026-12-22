"""How often does the merge join two different gold items? Run it before using a merge model (task E).

Usage:
    uv run --extra entailment python scripts/check_merge.py                # dev split, a few minutes on a CPU

Two gold items of the same type in one meeting are different by definition, so every pair the merge
accepts is a wrong merge. Also counts the pairs that share an evidence utterance: the wrong merges of
a "same type + shared utterance" rule. It says nothing about missed duplicates; those need real output.
"""

import argparse
from itertools import combinations
from pathlib import Path

from agentda.ledger.ledger import LedgerItem
from agentda.ledger.merge import ComparedPair, compare_items, find_owner_words
from agentda.ledger.operations import ItemType
from agentda.loaders.ami import load_ann_with_counts, load_meeting, load_split
from agentda.schema.meeting_ann import Item


def to_ledger_items(items: list[Item], item_type: ItemType) -> list[LedgerItem]:
    """Gold items in the form the merge reads."""
    converted: list[LedgerItem] = []
    for number, item in enumerate(items, start=1):
        item_id = f"{item_type}_{number}"
        converted.append(LedgerItem(id=item_id, type=item_type, desc=item.desc, evidence=item.evidence, first_chunk=1))
    return converted


def print_pairs(title: str, pairs: list[tuple[str, ComparedPair]], descs: dict[tuple[str, str], str]) -> None:
    """Print the number of pairs, then the two descriptions of each."""
    print(f"  {title}: {len(pairs)}")
    for meeting_id, pair in pairs:
        print(f"    {meeting_id}: {descs[(meeting_id, pair.first)]} | {descs[(meeting_id, pair.second)]}")


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/AMI"), help="AMI data folder")
    parser.add_argument("--split", choices=["dev", "pilot"], default="dev", help="never the test split")
    parser.add_argument("--model", default="microsoft/deberta-large-mnli", help="entailment model")
    args = parser.parse_args()

    n_pairs = 0
    n_shared = 0
    merged: list[tuple[str, ComparedPair]] = []
    one_way: list[tuple[str, ComparedPair]] = []
    descs: dict[tuple[str, str], str] = {}
    for meeting_id in load_split("splits/ami.json", args.split):
        owner_words = find_owner_words(load_meeting(args.root / meeting_id))
        gold, _counts = load_ann_with_counts(args.root / meeting_id)
        items = to_ledger_items(gold.decisions, "decision")
        items.extend(to_ledger_items(gold.problems, "problem"))
        items.extend(to_ledger_items(gold.action_items, "action_item"))

        for item in items:
            descs[(meeting_id, item.id)] = item.desc
        for first, second in combinations(items, 2):
            if first.type == second.type:
                n_pairs += 1
                if set(first.evidence) & set(second.evidence):
                    n_shared += 1
        for pair in compare_items(items, owner_words, args.model):
            if pair.is_same_item():
                merged.append((meeting_id, pair))
            elif pair.is_one_way():
                one_way.append((meeting_id, pair))

    print(f"{args.split}: {n_pairs} pairs of different gold items of the same type")
    print_pairs("wrong merges (entailment in both directions)", merged, descs)
    print_pairs("one direction only (logged, not merged)", one_way, descs)
    print(f"  pairs that share an evidence utterance: {n_shared}")


if __name__ == "__main__":
    main()
