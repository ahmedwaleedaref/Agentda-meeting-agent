"""DataLoaders of the S1 selector.

build_dataloader is ported from smi/inputs/loader.py (C1/encoder-baseline @ 1fefa4d). Changes from smi:
meetings + labels instead of split_dir ; allow_test and keep_labels dropped (see dataset.py).
"""

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from agentda.schema import Meeting
from agentda.selector.collator import SegmentCollator
from agentda.selector.dataset import UtteranceWindowDataset
from agentda.selector.sampler import LengthBucketBatchSampler


def build_dataloader(
    meetings: list[Meeting],
    labels: dict[str, int] | None,
    tokenizer: PreTrainedTokenizerBase,
    past_k: int,
    future_k: int,
    batch_size: int,
    chunk_batches: int,
    shuffle: bool,
    max_length: int,
    separator: str,
    markers: tuple[str, str] = ("[T]", "[/T]"),
    suffix: str = "",
    seed: int = 0,
    speaker_tags: bool = False,
) -> DataLoader:
    """
    the input pipeline of one split (design A) :
    UtteranceWindowDataset -> LengthBucketBatchSampler -> SegmentCollator -> DataLoader.
    every argument is passed through unchanged to the object that owns it (see their docstrings).

    num_workers = 0 : batches are prepared in the main process ; loading costs a few ms per batch ,
                      and the collator's counters (n_items , n_truncated) only count in the main process.
    pin_memory      : on when a GPU is available (faster copies to the GPU).
    the collator is reachable as dataloader.collate_fn , e.g. to read n_truncated after an epoch.
    """
    dataset = UtteranceWindowDataset(meetings, labels, past_k, future_k)
    sampler = LengthBucketBatchSampler(dataset, batch_size, chunk_batches, shuffle, seed=seed)
    collator = SegmentCollator(
        tokenizer, max_length, separator, markers=markers, suffix=suffix, speaker_tags=speaker_tags
    )

    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def build_chunk_dataloader(
    meetings: list[Meeting],
    labels: dict[str, int] | None,
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int,
    past_k: int,
    future_k: int,
    chunks_per_batch: int,
    shuffle: bool,
    max_length: int,
    separator: str,
    markers: tuple[str, str] = ("[T]", "[/T]"),
    seed: int = 0,
    speaker_tags: bool = False,
) -> DataLoader:
    """
    the input pipeline of designs B and C : MeetingChunkDataset -> ChunkCollator -> DataLoader.
    past_k = future_k = 0 is design B ; > 0 is design C.
    """
    raise NotImplementedError
