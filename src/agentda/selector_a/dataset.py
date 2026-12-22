"""Windows for the selector: one example per utterance, with its k neighbours on each side.

No torch here: a ``WindowDataset`` is a plain list-like object that ``torch.utils.data.DataLoader`` accepts.
Every utterance is kept (no length filter): a short "yeah" can be the acceptance that makes a decision.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from agentda.loaders.ami import load_ann, load_meeting
from agentda.selector_a.labels import selector_labels

MARKER = re.compile(r"<[^>]+>")  # AMI markers: <disfmarker>, <vocalsound>, ...
SPACES = re.compile(r"\s+")


def clean_text(text: str, strip_markers: bool) -> str:
    """The text the encoder sees: AMI markers dropped if ``strip_markers``, spaces collapsed."""
    if strip_markers:
        text = MARKER.sub(" ", text)
    return SPACES.sub(" ", text).strip()


@dataclass
class Turn:
    """One utterance as the window shows it: original speaker letter and cleaned text."""

    speaker: str
    text: str


@dataclass
class WindowItem:
    """One training / scoring example: a target utterance and its context, both sides in speaking order."""

    utt_id: str
    meeting_id: str
    label: int
    target: Turn
    left: list[Turn]  # left[0] is the farthest
    right: list[Turn]  # right[0] is the closest


def meeting_windows(folder: Path, k: int, strip_markers: bool) -> list[WindowItem]:
    """One ``WindowItem`` per utterance of the meeting in ``folder``; windows stop at the meeting's edges."""
    meeting = load_meeting(folder)
    labels = selector_labels(meeting, load_ann(folder))
    turns: list[Turn] = []
    for utterance in meeting.utterances:
        turns.append(Turn(speaker=utterance.speaker, text=clean_text(utterance.text, strip_markers)))

    items: list[WindowItem] = []
    for i in range(len(turns)):
        item = WindowItem(
            utt_id=meeting.utterances[i].id,
            meeting_id=meeting.id,
            label=labels[i],
            target=turns[i],
            left=turns[max(0, i - k) : i],
            right=turns[i + 1 : i + 1 + k],
        )
        items.append(item)
    return items


class WindowDataset:
    """All windows of the given meetings, meeting by meeting, utterances in transcript order."""

    def __init__(self, root: str | Path, meeting_ids: list[str], k: int, strip_markers: bool) -> None:
        self.items: list[WindowItem] = []
        for meeting_id in meeting_ids:
            self.items.extend(meeting_windows(Path(root) / meeting_id, k, strip_markers))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> WindowItem:
        return self.items[index]
