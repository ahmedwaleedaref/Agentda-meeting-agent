"""Batches of windows with similar length, so little padding is wasted (port of smi's LengthBucketBatchSampler).

Train: shuffle -> chunks of ``chunk_batches`` batches -> sort each chunk by length -> cut into batches -> shuffle
the batch order. A new shuffle every epoch, reproducible from ``seed``.
Eval: longest first, so an out-of-memory error shows up on the first batch, not after an hour.
"""

import math
import random
from collections.abc import Iterator

from agentda.selector_a.dataset import WindowItem


def char_length(item: WindowItem) -> int:
    """Characters in the whole window: a cheap stand-in for its token count."""
    length = len(item.target.text)
    for turn in item.left:
        length += len(turn.text)
    for turn in item.right:
        length += len(turn.text)
    return length


def _sort_by_length(indices: list[int], lengths: list[int], longest_first: bool) -> list[int]:
    """``indices`` ordered by ``lengths[i]`` (ties by index)."""
    pairs: list[tuple[int, int]] = []
    for i in indices:
        pairs.append((lengths[i], i))
    pairs.sort(reverse=longest_first)
    ordered: list[int] = []
    for _length, i in pairs:
        ordered.append(i)
    return ordered


def _cut(indices: list[int], batch_size: int) -> list[list[int]]:
    """Consecutive batches of ``batch_size`` (the last one may be smaller)."""
    batches: list[list[int]] = []
    for start in range(0, len(indices), batch_size):
        batches.append(indices[start : start + batch_size])
    return batches


class LengthBucketBatchSampler:
    """Yields lists of dataset indices; pass it as ``DataLoader(batch_sampler=...)``."""

    def __init__(self, lengths: list[int], batch_size: int, chunk_batches: int, shuffle: bool, seed: int = 0) -> None:
        if batch_size < 1 or chunk_batches < 1:
            raise ValueError(f"batch_size and chunk_batches must be >= 1, got {batch_size} and {chunk_batches}")
        self.lengths = lengths
        self.batch_size = batch_size
        self.chunk_size = chunk_batches * batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[list[int]]:
        indices = list(range(len(self.lengths)))
        if not self.shuffle:
            yield from _cut(_sort_by_length(indices, self.lengths, longest_first=True), self.batch_size)
            return
        self.rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.chunk_size):
            chunk = _sort_by_length(indices[start : start + self.chunk_size], self.lengths, longest_first=False)
            batches.extend(_cut(chunk, self.batch_size))
        self.rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        """Batches per epoch; every chunk but the last is a whole number of batches, so this is exact."""
        return math.ceil(len(self.lengths) / self.batch_size)
