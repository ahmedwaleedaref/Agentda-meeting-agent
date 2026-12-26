"""Cut a rendered transcript into chunks.

Stand-in until task A (T0) delivers the shared chunk planner and token counter: sizes are estimated
from characters, cuts fall only between utterances, and there is no overlap.
"""

import math

from pydantic import BaseModel

# Measured on the 20 dev meetings rendered plain: 38,626 characters / 14.7K Qwen3.8 tokens per meeting.
CHARS_PER_TOKEN = 2.63


class Chunk(BaseModel):
    """Consecutive utterances shown to the model in one call. ``texts`` maps short ID -> utterance text."""

    number: int  # 1-based
    lines: list[str]
    texts: dict[str, str]


def plan_chunks(lines: list[str], texts: dict[str, str], chunk_tokens: int) -> list[Chunk]:
    """Split the rendered lines into chunks of nearly equal size, about ``chunk_tokens`` at most.

    ``lines`` and ``texts`` describe the same utterances in the same order. Equal sizes avoid a tiny
    last chunk, which would be read with almost no context.
    """
    if len(lines) != len(texts):
        raise ValueError(f"{len(lines)} transcript lines for {len(texts)} utterances")
    if not lines:
        return []

    total_chars = 0
    for line in lines:
        total_chars += len(line) + 1  # + newline

    n_chunks = math.ceil(total_chars / (chunk_tokens * CHARS_PER_TOKEN))
    target_chars = total_chars / n_chunks

    current = Chunk(number=1, lines=[], texts={})
    chunks: list[Chunk] = [current]
    chars_before = 0  # characters in all lines placed so far

    for line, short_id in zip(lines, texts, strict=True):
        current_is_full = chars_before >= target_chars * current.number
        if current.lines and current_is_full:
            current = Chunk(number=current.number + 1, lines=[], texts={})
            chunks.append(current)

        current.lines.append(line)
        current.texts[short_id] = texts[short_id]
        chars_before += len(line) + 1

    return chunks
