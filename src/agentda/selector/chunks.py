"""Cut a meeting of ``n`` utterances into chunks for the sequence layer.

A chunk is ``(start, end)``: utterances ``start .. end - 1``.

- Training: chunks that do not overlap, so each utterance is trained on once per epoch. The first chunk is
  shortened by a start offset that changes every epoch, so chunk edges fall in different places.
- Inference: chunks of ``size`` with stride ``size // 2``; each utterance is scored in the chunk where it sits
  nearest the centre, so no utterance is judged from the edge of a chunk when a better chunk exists.
- ``size = 0`` means the whole meeting is one chunk (used with a frozen encoder).
"""


def train_chunks(n: int, size: int, offset: int) -> list[tuple[int, int]]:
    """Non-overlapping chunks covering ``0 .. n - 1``; the first one has length ``offset`` if ``offset > 0``.

    ``size = 0``: one chunk ``(0, n)``. Raises ``ValueError`` if ``offset`` is not in ``[0, size)``.
    """
    if size == 0:
        return [(0, n)]
    if offset < 0 or offset >= size:
        raise ValueError(f"offset must be in [0, {size}), got {offset}")
    chunks: list[tuple[int, int]] = []
    start = 0
    if offset > 0:
        chunks.append((0, min(offset, n)))
        start = offset
    while start < n:
        end = min(start + size, n)
        chunks.append((start, end))
        start = end
    return chunks


def inference_chunks(n: int, size: int) -> list[tuple[int, int]]:
    """Chunks of ``size`` with stride ``size // 2``; the last chunk ends at ``n`` (it may start earlier than the stride).

    ``size = 0`` or ``n <= size``: one chunk ``(0, n)``.
    """
    if size == 0 or n <= size:
        return [(0, n)]
    stride = size // 2
    chunks: list[tuple[int, int]] = []
    start = 0
    while start + size < n:
        chunks.append((start, start + size))
        start += stride
    chunks.append((n - size, n))
    return chunks


def central_chunk(n: int, chunks: list[tuple[int, int]]) -> list[int]:
    """Per utterance ``0 .. n - 1``, the index of the chunk in which it is nearest the chunk's centre.

    Distance is ``|i - (start + end - 1) / 2|``; a tie goes to the earlier chunk.
    Raises ``ValueError`` if some utterance is in no chunk.
    """
    assignment: list[int] = []
    for i in range(n):
        best_index = -1
        best_distance = 0.0
        for index, (start, end) in enumerate(chunks):
            if i < start or i >= end:
                continue
            distance = abs(i - (start + end - 1) / 2)
            if best_index == -1 or distance < best_distance:
                best_index = index
                best_distance = distance
        if best_index == -1:
            raise ValueError(f"utterance {i} is in no chunk")
        assignment.append(best_index)
    return assignment
