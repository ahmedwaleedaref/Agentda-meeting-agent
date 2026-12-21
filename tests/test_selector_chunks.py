"""Tests for chunking and threshold picking (pure functions; expected values worked out by hand)."""

import pytest

from agentda.selector.chunks import central_chunk, inference_chunks, train_chunks
from agentda.selector.threshold import pick_threshold


def test_train_chunks_without_offset() -> None:
    assert train_chunks(10, 4, 0) == [(0, 4), (4, 8), (8, 10)]


def test_train_chunks_with_offset() -> None:
    # first chunk has length 3, then chunks of 4 from 3
    assert train_chunks(10, 4, 3) == [(0, 3), (3, 7), (7, 10)]


def test_train_chunks_cover_every_utterance_once() -> None:
    for offset in range(5):
        covered: list[int] = []
        for start, end in train_chunks(13, 5, offset):
            for i in range(start, end):
                covered.append(i)
        assert covered == list(range(13))


def test_bad_offset_raises() -> None:
    with pytest.raises(ValueError, match="offset"):
        train_chunks(10, 4, 4)


def test_size_zero_is_the_whole_meeting() -> None:
    assert train_chunks(10, 0, 0) == [(0, 10)]
    assert inference_chunks(10, 0) == [(0, 10)]


def test_inference_chunks_overlap_by_half() -> None:
    # stride 2: starts 0, 2, 4 (4 + 4 < 10), then the last chunk ends at 10 and starts at 6
    assert inference_chunks(10, 4) == [(0, 4), (2, 6), (4, 8), (6, 10)]


def test_short_meeting_is_one_chunk() -> None:
    assert inference_chunks(3, 4) == [(0, 3)]


def test_central_chunk() -> None:
    # centres: (0+3)/2 = 1.5, (2+5)/2 = 3.5, (4+7)/2 = 5.5, (6+9)/2 = 7.5
    # i=2: |2-1.5| = 0.5 < |2-3.5| = 1.5 -> chunk 0; i=3: 1.5 vs 0.5 -> chunk 1; i=5: 1.5 vs 0.5 -> chunk 2
    chunks = [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert central_chunk(10, chunks) == [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]


def test_central_chunk_tie_goes_to_the_earlier_chunk() -> None:
    # i=2 in (0, 4) (centre (0+3)/2 = 1.5, distance 0.5) and (2, 4) (centre (2+3)/2 = 2.5, distance 0.5)
    assert central_chunk(4, [(0, 4), (2, 4)])[2] == 0


def test_uncovered_utterance_raises() -> None:
    with pytest.raises(ValueError, match="utterance 3"):
        central_chunk(4, [(0, 3)])


def test_threshold_reaches_target_recall() -> None:
    # positives' scores, highest first: 0.9, 0.7, 0.5; target 0.6 -> ceil(0.6 * 3) = ceil(1.8) = 2 -> 2nd = 0.7
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    labels = [1, 0, 1, 0, 1]
    assert pick_threshold(scores, labels, 0.6) == 0.7
    # target 1.0 -> all 3 positives -> 0.5
    assert pick_threshold(scores, labels, 1.0) == 0.5


def test_threshold_float_rounding() -> None:
    # 0.9 * 10 is 9.000000000000002 in floating point; it must still mean 9 positives, not 10
    scores: list[float] = []
    labels: list[int] = []
    for i in range(10):
        scores.append(1.0 - i / 10)  # 1.0, 0.9, ..., 0.1
        labels.append(1)
    assert pick_threshold(scores, labels, 0.9) == pytest.approx(0.2)  # 9th highest


def test_threshold_without_positives_raises() -> None:
    with pytest.raises(ValueError, match="no positive"):
        pick_threshold([0.5], [0], 0.9)
