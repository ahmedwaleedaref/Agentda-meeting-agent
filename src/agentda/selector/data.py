"""Meetings as selector examples: text, speaker features, gold labels and groups, and token IDs."""

import re
from dataclasses import dataclass, field
from pathlib import Path

from transformers import PreTrainedTokenizerBase

from agentda.loaders.ami import load_ann, load_meeting
from agentda.selector.features import same_as_previous, speaker_indices
from agentda.selector.gold import evidence_groups, selector_labels

MARKER = re.compile(r"<[^>]+>")  # AMI markers: <disfmarker>, <vocalsound>, ...
SPACES = re.compile(r"\s+")


def clean_text(text: str, strip_markers: bool) -> str:
    """The utterance text the encoder sees: markers dropped if ``strip_markers``, spaces collapsed."""
    if strip_markers:
        text = MARKER.sub(" ", text)
    return SPACES.sub(" ", text).strip()


@dataclass
class MeetingExample:
    """One meeting, utterances in time order."""

    meeting_id: str
    utt_ids: list[str]
    texts: list[str]
    speakers: list[int]  # speaker index by first appearance
    same: list[int]  # 1 if same speaker as the previous utterance
    labels: list[int]  # 1 if evidence for any gold item
    groups: list[tuple[str, list[str]]]  # gold evidence per item
    token_ids: list[list[int]] = field(default_factory=list)  # filled by ``tokenize_examples``


def load_example(folder: Path, max_speakers: int, strip_markers: bool) -> MeetingExample:
    """Load one meeting folder (``data/AMI/<meeting_id>``) as an example."""
    meeting = load_meeting(folder)
    ann = load_ann(folder)
    label_of = selector_labels(meeting, ann)
    utt_ids: list[str] = []
    texts: list[str] = []
    labels: list[int] = []
    for utterance in meeting.utterances:
        utt_ids.append(utterance.id)
        texts.append(clean_text(utterance.text, strip_markers))
        labels.append(label_of[utterance.id])
    return MeetingExample(
        meeting_id=meeting.id,
        utt_ids=utt_ids,
        texts=texts,
        speakers=speaker_indices(meeting, max_speakers),
        same=same_as_previous(meeting),
        labels=labels,
        groups=evidence_groups(ann),
    )


def load_examples(root: Path, meeting_ids: list[str], max_speakers: int, strip_markers: bool) -> list[MeetingExample]:
    """Load the meetings of a split."""
    examples: list[MeetingExample] = []
    for meeting_id in meeting_ids:
        examples.append(load_example(root / meeting_id, max_speakers, strip_markers))
    return examples


def tokenize_examples(examples: list[MeetingExample], tokenizer: PreTrainedTokenizerBase, max_tokens: int) -> None:
    """Fill each example's ``token_ids``: one list per utterance, special tokens included, cut at ``max_tokens``."""
    for example in examples:
        encoded = tokenizer(example.texts, truncation=True, max_length=max_tokens)
        example.token_ids = encoded["input_ids"]


def positive_weight(examples: list[MeetingExample]) -> float:
    """Negatives / positives over the examples (the default ``pos_weight``)."""
    positives = 0
    total = 0
    for example in examples:
        for label in example.labels:
            positives += label
            total += 1
    if positives == 0:
        raise ValueError("no positive utterance in the train split")
    return (total - positives) / positives
