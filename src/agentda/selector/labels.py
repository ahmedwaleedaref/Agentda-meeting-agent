"""S1 labels: an utterance is "yes" if it is in the evidence of any gold item, else "no"."""

from typing import Final

from agentda.schema import Meeting, MeetingAnn

# class i of the model = LABELS[i] ; same index the dataset uses (ported idea: smi/labels.py LABELS)
LABELS: Final[tuple[str, ...]] = ("no", "yes")

# the class the selection metric and the threshold are about
POSITIVE: Final[str] = "yes"


def gold_evidence_ids(ann: MeetingAnn) -> set[str]:
    """Union of the evidence IDs of every gold item of every type (action_items, decisions, problems).

    Items with empty evidence add nothing. An utterance in several items is counted once.
    """
    raise NotImplementedError


def utterance_labels(meeting: Meeting, ann: MeetingAnn) -> dict[str, int]:
    """Gold label index of every utterance of ``meeting``: {utterance id: LABELS.index("yes" or "no")}.

    "yes" if the utterance id is in ``gold_evidence_ids(ann)``. Raises ValueError if an evidence id
    is not an utterance of the meeting (see ``loaders.ami.validate_ann``).
    """
    raise NotImplementedError
