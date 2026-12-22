"""Windows -> token tensors, in the layout of the design document:

    [CLS] B: ... C: ... [SEP] [T] A: target [/T] [SEP] C: ... B: ... [SEP]

- Speakers are relabelled per window: the target's speaker is A, the others B, C, ... by first appearance in
  speaking order. Real speaker IDs and AMI roles never reach the model.
- A part with no utterances (k = 0, or the meeting's first / last utterance) is left out with its [SEP].
- Too long for ``max_tokens``: the farthest context utterance is dropped first (the side with more utterances
  left; the right side on a tie), one at a time. The target is cut only if it alone does not fit.
"""

import torch
from transformers import PreTrainedTokenizerBase

from agentda.selector_a.dataset import WindowItem

OPEN = "[T]"
CLOSE = "[/T]"
N_SPECIAL = 4  # room kept for [CLS] + up to 3 [SEP]


def speaker_letters(item: WindowItem) -> dict[str, str]:
    """Original speaker -> window letter: target speaker A, the others B, C, ... by first appearance."""
    letters = {item.target.speaker: "A"}
    for turn in item.left + [item.target] + item.right:
        if turn.speaker not in letters:
            letters[turn.speaker] = chr(ord("A") + len(letters))
    return letters


def window_segments(item: WindowItem) -> tuple[list[str], str, list[str]]:
    """The window as text pieces ``(left, target, right)``, each utterance as ``"<letter>: <text>"``."""
    letters = speaker_letters(item)
    left: list[str] = []
    for turn in item.left:
        left.append(f"{letters[turn.speaker]}: {turn.text}")
    right: list[str] = []
    for turn in item.right:
        right.append(f"{letters[turn.speaker]}: {turn.text}")
    target = f"{OPEN} A: {item.target.text} {CLOSE}"
    return left, target, right


def _total(parts: list[list[int]]) -> int:
    """Number of tokens in a list of token lists."""
    total = 0
    for part in parts:
        total += len(part)
    return total


def fit_window(
    left: list[list[int]], target: list[int], right: list[list[int]], budget: int
) -> tuple[list[list[int]], list[int], list[list[int]], int]:
    """Drop the farthest context utterances until the window fits ``budget`` tokens.

    Returns ``(left, target, right, n_dropped)``; ``target`` is cut to ``budget`` only if it alone is too long.
    """
    left = list(left)
    right = list(right)
    n_dropped = 0
    while left or right:
        if _total(left) + len(target) + _total(right) <= budget:
            break
        if len(left) > len(right):
            left.pop(0)
        else:
            right.pop()
        n_dropped += 1
    return left, target[:budget], right, n_dropped


def assemble(left: list[list[int]], target: list[int], right: list[list[int]], cls_id: int, sep_id: int) -> list[int]:
    """``[CLS] left [SEP] target [SEP] right [SEP]``, leaving out an empty side and its [SEP]."""
    ids = [cls_id]
    if left:
        for part in left:
            ids.extend(part)
        ids.append(sep_id)
    ids.extend(target)
    ids.append(sep_id)
    if right:
        for part in right:
            ids.extend(part)
        ids.append(sep_id)
    return ids


class WindowCollator:
    """``DataLoader(collate_fn=...)``: a list of ``WindowItem`` -> one padded batch.

    Counters since creation: ``n_windows``, ``n_shortened`` (windows that lost context), ``n_target_cut``.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_tokens: int) -> None:
        if max_tokens <= N_SPECIAL:
            raise ValueError(f"max_tokens must be > {N_SPECIAL}, got {max_tokens}")
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.n_windows = 0
        self.n_shortened = 0
        self.n_target_cut = 0

    def encode(self, items: list[WindowItem]) -> list[list[int]]:
        """Token IDs of each window, special tokens included, at most ``max_tokens`` long.

        All text pieces of the batch go through the tokenizer in one call.
        """
        texts: list[str] = []
        shapes: list[tuple[int, int]] = []  # (len(left), len(right)) per item, to split the pieces again
        for item in items:
            left, target, right = window_segments(item)
            texts.extend(left)
            texts.append(target)
            texts.extend(right)
            shapes.append((len(left), len(right)))
        pieces = self.tokenizer(texts, add_special_tokens=False)["input_ids"]

        budget = self.max_tokens - N_SPECIAL
        windows: list[list[int]] = []
        pos = 0
        for n_left, n_right in shapes:
            left = pieces[pos : pos + n_left]
            target = pieces[pos + n_left]
            right = pieces[pos + n_left + 1 : pos + n_left + 1 + n_right]
            pos += n_left + 1 + n_right
            left, cut_target, right, n_dropped = fit_window(left, target, right, budget)
            if n_dropped > 0:
                self.n_shortened += 1
            if len(cut_target) < len(target):
                self.n_target_cut += 1
            windows.append(assemble(left, cut_target, right, self.tokenizer.cls_token_id, self.tokenizer.sep_token_id))
        self.n_windows += len(windows)
        return windows

    def __call__(self, items: list[WindowItem]) -> dict:
        """``{"input_ids", "attention_mask", "labels", "utt_ids"}``, padded on the right to the longest window."""
        windows = self.encode(items)
        longest = 0
        for ids in windows:
            longest = max(longest, len(ids))
        input_ids = torch.full((len(windows), longest), self.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(windows), longest), dtype=torch.long)
        labels: list[float] = []
        utt_ids: list[str] = []
        for row, ids in enumerate(windows):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, : len(ids)] = 1
            labels.append(float(items[row].label))
            utt_ids.append(items[row].utt_id)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(labels),
            "utt_ids": utt_ids,
        }
