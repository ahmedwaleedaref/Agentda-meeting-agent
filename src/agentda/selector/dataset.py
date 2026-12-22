"""Datasets of the S1 selector: one item per utterance (designs A, C) or per chunk of utterances (B, C).

Ported from smi/inputs/dataset.py (C1/encoder-baseline @ 1fefa4d). Changes from smi:
- reads Meeting objects (loaders.ami.load_meeting) instead of per-meeting JSONL files;
- the label comes from a {utterance id: label index} dict (labels.utterance_labels) instead of the row;
- the test-split guard (allow_test) and keep_labels are dropped: the caller picks the meetings.
"""

from typing import TypedDict

from torch.utils.data import Dataset

from agentda.schema import Meeting


class SegmentItem(TypedDict):
    """
    one item = one target utterance with its context window, shared by every model family.
    seg_id      : id of the target utterance (Utterance.id, the same ID gold evidence uses)
    label       : index of the gold label in labels.LABELS ; None when no labels are given
    left        : texts of the utterances before the target ; index 0 = closest , index k-1 = farthest
                  (reverse speaking order : renderers must reverse it before joining)
    target_text : text of the target utterance
    right       : texts of the utterances after the target ; index 0 = closest , index k-1 = farthest
    left_speakers  : speaker of each left utterance , same order as left
    target_speaker : speaker of the target utterance
    right_speakers : speaker of each right utterance , same order as right
    """

    seg_id: str
    label: int | None
    left: list[str]
    target_text: str
    right: list[str]
    left_speakers: list[str]
    target_speaker: str
    right_speakers: list[str]


class UtteranceWindowDataset(Dataset):
    """
    every utterance of the given meetings, each with up to past_k utterances before and future_k after it,
    clipped at meeting boundaries (design A ; design C's per-utterance windows).
    no tokenizer and no rendering : items are plain text.
    """

    def __init__(
        self,
        meetings: list[Meeting],
        labels: dict[str, int] | None,
        past_k: int,
        future_k: int,
    ) -> None:
        """
        meetings : the meetings of one split (e.g. load_meeting for every id of load_split(..., "train")) ;
                   utterances are already in start-time order (load_meeting sorts them)
        labels   : utterance id -> label index (labels.utterance_labels of every meeting) ;
                   None = no gold (items get label None)
        past_k   : number of utterances before the target (0 = none)
        future_k : number of utterances after the target (0 = none)

        meetings are read in the order given and utterances in meeting order,
        so index i is the same utterance on every machine if the caller sorts the meetings.
        raises ValueError on : negative past_k / future_k ,
                               labels given but missing an utterance id
        """
        if past_k < 0 or future_k < 0:
            raise ValueError(f"past_k and future_k must be >= 0, got {past_k} and {future_k}")

        data_list: list[SegmentItem] = []
        for meeting in meetings:
            utterances = meeting.utterances

            for i in range(len(utterances)):
                utterance = utterances[i]

                # previous utterances, closest first, stop at the start of the meeting
                left: list[str] = []
                left_speakers: list[str] = []
                for step in range(1, past_k + 1):
                    j = i - step
                    if j < 0:
                        break
                    left.append(utterances[j].text)
                    left_speakers.append(utterances[j].speaker)

                # next utterances, closest first, stop at the end of the meeting
                right: list[str] = []
                right_speakers: list[str] = []
                for step in range(1, future_k + 1):
                    j = i + step
                    if j >= len(utterances):
                        break
                    right.append(utterances[j].text)
                    right_speakers.append(utterances[j].speaker)

                if labels is None:
                    label = None
                else:
                    if utterance.id not in labels:
                        raise ValueError(f"{meeting.id}: utterance {utterance.id!r} has no label")
                    label = labels[utterance.id]

                item = SegmentItem(
                    seg_id=utterance.id,
                    label=label,
                    left=left,
                    target_text=utterance.text,
                    right=right,
                    left_speakers=left_speakers,
                    target_speaker=utterance.speaker,
                    right_speakers=right_speakers,
                )
                data_list.append(item)

        self.data = data_list

    def __len__(self) -> int:
        """number of utterances in the split."""
        return len(self.data)

    def __getitem__(self, index: int) -> SegmentItem:
        """the index-th utterance (meetings in the given order , utterances in meeting order) with its context."""
        return self.data[index]


class ChunkItem(TypedDict):
    """
    one item of design B / C = one chunk of consecutive utterances of one meeting.
    meeting_id     : the meeting the chunk comes from
    utterances     : one SegmentItem per utterance of the chunk, in meeting order
                     (B: past_k = future_k = 0 ; C: each with its own +-k window)
    speaker_index  : per utterance, the speaker's index by first appearance in the MEETING (0, 1, 2, ...) ;
                     meeting-relative, never the AMI role (the PDF's "speaker embeddings leak")
    same_as_prev   : per utterance, 1 if its speaker is the previous utterance's speaker, else 0
    """

    meeting_id: str
    utterances: list[SegmentItem]
    speaker_index: list[int]
    same_as_prev: list[int]


class MeetingChunkDataset(Dataset):
    """Designs B and C: each meeting cut into chunks of ``chunk_size`` consecutive utterances (64-128)."""

    def __init__(
        self,
        meetings: list[Meeting],
        labels: dict[str, int] | None,
        chunk_size: int,
        past_k: int,
        future_k: int,
    ) -> None:
        """
        meetings   : as in UtteranceWindowDataset
        labels     : as in UtteranceWindowDataset
        chunk_size : utterances per chunk ; the last chunk of a meeting may be shorter
        past_k     : per-utterance window before (0 = design B ; > 0 = design C)
        future_k   : per-utterance window after  (0 = design B ; > 0 = design C)
        every utterance is in exactly one chunk.
        """
        raise NotImplementedError

    def __len__(self) -> int:
        """number of chunks."""
        raise NotImplementedError

    def __getitem__(self, index: int) -> ChunkItem:
        """the index-th chunk."""
        raise NotImplementedError
