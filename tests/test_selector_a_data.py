"""Tests for the selector_a data pipeline: windows, sampler and collator (needs the selector-a extra)."""

from pathlib import Path

import pytest

pytest.importorskip("torch")

from agentda.selector_a.collator import WindowCollator, assemble, fit_window, speaker_letters, window_segments  # noqa: E402
from agentda.selector_a.dataset import Turn, WindowItem, clean_text, meeting_windows  # noqa: E402
from agentda.selector_a.sampler import LengthBucketBatchSampler  # noqa: E402

TOY = Path(__file__).parent / "fixtures" / "toy" / "TOY01a"


def make_item(left: list[Turn], target: Turn, right: list[Turn], label: int = 0, utt_id: str = "u") -> WindowItem:
    """A hand-made window."""
    return WindowItem(utt_id=utt_id, meeting_id="M", label=label, target=target, left=left, right=right)


class FakeTokenizer:
    """Splits on spaces; a new word gets the next free ID from 10. [CLS] = 1, [SEP] = 2, [PAD] = 0."""

    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def __call__(self, texts: list[str], add_special_tokens: bool) -> dict[str, list[list[int]]]:
        assert add_special_tokens is False
        input_ids: list[list[int]] = []
        for text in texts:
            ids: list[int] = []
            for word in text.split():
                if word not in self.vocab:
                    self.vocab[word] = 10 + len(self.vocab)
                ids.append(self.vocab[word])
            input_ids.append(ids)
        return {"input_ids": input_ids}


def test_clean_text() -> None:
    assert clean_text("Um <disfmarker> we  could", strip_markers=True) == "Um we could"
    assert clean_text("Um <disfmarker> we  could", strip_markers=False) == "Um <disfmarker> we could"


def test_meeting_windows_toy() -> None:
    # Toy utterances in time order: 1, 2, 3, 4 (9.5 s), 5 (12.2 s), 6 ... 10. Index 3 = utterance 4 (A).
    items = meeting_windows(TOY, k=1, strip_markers=True)
    assert len(items) == 10
    assert items[0].left == []
    assert items[9].right == []
    assert items[3].target == Turn("A", "Okay , so we go with the stronger clip .")
    assert items[3].left == [Turn("C", "Um we could add a stronger clip .")]  # marker stripped
    assert items[3].right == [Turn("B", "Yeah .")]
    assert items[3].label == 1  # utterance 4 is evidence of the "stronger clip" decision


def test_speaker_letters_and_segments() -> None:
    # Target speaker C -> A; then by first appearance in speaking order: A -> B (left), B -> C (right).
    item = make_item([Turn("A", "x"), Turn("C", "y")], Turn("C", "z"), [Turn("B", "w")])
    assert speaker_letters(item) == {"C": "A", "A": "B", "B": "C"}
    assert window_segments(item) == (["B: x", "A: y"], "[T] A: z [/T]", ["C: w"])


def test_fit_window() -> None:
    left = [[1, 1], [2, 2, 2]]  # 5 tokens, [1, 1] is the farthest
    right = [[3], [4, 4, 4, 4]]  # 5 tokens, [4, 4, 4, 4] is the farthest
    target = [9, 9]
    # 5 + 2 + 5 = 12 fits 12: nothing dropped.
    assert fit_window(left, target, right, 12) == (left, target, right, 0)
    # Budget 9: 2 vs 2 utterances, tie -> drop right's farthest -> 5 + 2 + 1 = 8 <= 9.
    assert fit_window(left, target, right, 9) == (left, target, [[3]], 1)
    # Budget 5: then 2 left vs 1 right -> drop [1, 1] -> 3 + 2 + 1 = 6; tie -> drop [3] -> 3 + 2 = 5 <= 5.
    assert fit_window(left, target, right, 5) == ([[2, 2, 2]], target, [], 3)
    # Budget 1: all 4 context utterances dropped, then the target itself is cut to 1 token.
    assert fit_window(left, target, right, 1) == ([], [9], [], 4)


def test_assemble() -> None:
    assert assemble([[5], [6]], [7], [[8]], cls_id=1, sep_id=2) == [1, 5, 6, 2, 7, 2, 8, 2]
    assert assemble([[5], [6]], [7], [], cls_id=1, sep_id=2) == [1, 5, 6, 2, 7, 2]
    assert assemble([], [7], [], cls_id=1, sep_id=2) == [1, 7, 2]


def test_sampler_eval_longest_first() -> None:
    # Lengths by index: 0:5, 1:1, 2:4, 3:2, 4:3 -> longest first: 0, 2, 4, 3, 1 -> batches of 2.
    sampler = LengthBucketBatchSampler([5, 1, 4, 2, 3], batch_size=2, chunk_batches=1, shuffle=False)
    assert list(sampler) == [[0, 2], [4, 3], [1]]
    assert len(sampler) == 3  # ceil(5 / 2)


def test_sampler_train() -> None:
    lengths = list(range(100, 0, -1))
    sampler = LengthBucketBatchSampler(lengths, batch_size=4, chunk_batches=2, shuffle=True, seed=7)
    epoch1 = list(sampler)
    epoch2 = list(sampler)
    seen: list[int] = []
    for batch in epoch1:
        seen.extend(batch)
        for a, b in zip(batch, batch[1:]):
            assert lengths[a] <= lengths[b]  # sorted inside its chunk, so sorted inside each batch
    assert sorted(seen) == list(range(100))  # every window exactly once
    assert len(epoch1) == len(sampler) == 25  # 100 / 4
    assert epoch1 != epoch2  # a new shuffle every epoch
    again = LengthBucketBatchSampler(lengths, batch_size=4, chunk_batches=2, shuffle=True, seed=7)
    assert list(again) == epoch1  # same seed, same batches


def test_collator() -> None:
    first = make_item([Turn("A", "x")], Turn("B", "z"), [], label=1, utt_id="u1")
    second = make_item([], Turn("C", "z"), [], label=0, utt_id="u2")
    # Pieces in order: "B: x", "[T] A: z [/T]" (first), "[T] A: z [/T]" (second).
    # New words: B:=10 x=11 [T]=12 A:=13 z=14 [/T]=15.
    # first  = [CLS] 10 11 [SEP] 12 13 14 15 [SEP] -> 9 tokens
    # second = [CLS] 12 13 14 15 [SEP]             -> 6 tokens, padded with 3 x [PAD]
    batch = WindowCollator(FakeTokenizer(), max_tokens=512)([first, second])
    assert batch["input_ids"].tolist() == [[1, 10, 11, 2, 12, 13, 14, 15, 2], [1, 12, 13, 14, 15, 2, 0, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0, 0]]
    assert batch["labels"].tolist() == [1.0, 0.0]
    assert batch["utt_ids"] == ["u1", "u2"]


def test_collator_drops_context_to_fit() -> None:
    # max_tokens 8 -> budget 8 - 4 = 4. "B: x" (2) + target (4) = 6 > 4 -> drop "B: x" -> 4 fits.
    collator = WindowCollator(FakeTokenizer(), max_tokens=8)
    ids = collator.encode([make_item([Turn("A", "x")], Turn("B", "z"), [])])
    assert ids == [[1, 12, 13, 14, 15, 2]]  # B:=10 x=11 are tokenized first, then dropped
    assert collator.n_shortened == 1
    assert collator.n_target_cut == 0
