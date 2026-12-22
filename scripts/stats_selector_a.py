"""Window lengths in tokens for several k: how much the context costs, and how often max_tokens shortens a window.

Usage:
    uv run python scripts/stats_selector_a.py --config configs/base/selector_a.yaml --split train --k 0 2 3 5
"""

import argparse
import math

from transformers import AutoTokenizer

from agentda.loaders.ami import load_split
from agentda.selector_a.collator import WindowCollator
from agentda.selector_a.config import load_config
from agentda.selector_a.dataset import WindowDataset

BATCH = 512


def percentile(sorted_values: list[int], q: float) -> int:
    """The value at quantile ``q`` of an ascending list (nearest rank)."""
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base/selector_a.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--k", type=int, nargs="+", default=[0, 2, 3, 5])
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.encoder)
    meeting_ids = load_split(cfg.dataset.split_file, args.split)
    print(f"{args.split}: {len(meeting_ids)} meetings, max_tokens {cfg.window.max_tokens}")
    print("k   windows  mean  p50  p90  p99   max  shortened  target_cut")
    for k in args.k:
        dataset = WindowDataset(cfg.dataset.root, meeting_ids, k, cfg.window.strip_markers)
        collator = WindowCollator(tokenizer, cfg.window.max_tokens)
        lengths: list[int] = []
        for start in range(0, len(dataset), BATCH):
            for ids in collator.encode(dataset.items[start : start + BATCH]):
                lengths.append(len(ids))
        lengths.sort()
        mean = sum(lengths) / len(lengths)
        shortened = 100 * collator.n_shortened / collator.n_windows
        print(
            f"{k:<3} {len(lengths):>7} {mean:>5.0f} {percentile(lengths, 0.5):>4} {percentile(lengths, 0.9):>4} "
            f"{percentile(lengths, 0.99):>4} {lengths[-1]:>5} {shortened:>9.2f}% {collator.n_target_cut:>11}"
        )


if __name__ == "__main__":
    main()
