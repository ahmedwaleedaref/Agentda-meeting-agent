"""Gold targets for the selector, built from a meeting's gold items.

- ``selector_labels``: one 0/1 per utterance, 1 if it is evidence for any item. S1 trains and is scored on this.
- ``evidence_groups``: the evidence of each item kept apart. Used for recall by distance and pair recall.
"""

from agentda.loaders.ami import validate_ann
from agentda.schema import Meeting, MeetingAnn
from agentda.schema.meeting_ann import Item


def _all_items(ann: MeetingAnn) -> list[Item]:
    """Every item of ``ann``: action items, then decisions, then problems."""
    items: list[Item] = []
    items.extend(ann.action_items)
    items.extend(ann.decisions)
    items.extend(ann.problems)
    return items


def selector_labels(meeting: Meeting, ann: MeetingAnn) -> list[int]:
    """One label per utterance of ``meeting``, in transcript order: 1 if it is evidence for any item, else 0.

    Raises ``ValueError`` if ``ann`` belongs to another meeting or cites an unknown utterance ID.
    """
    validate_ann(ann, meeting)
    evidence_ids: set[str] = set()
    for item in _all_items(ann):
        for utt_id in item.evidence:
            evidence_ids.add(utt_id)

    labels: list[int] = []
    for utterance in meeting.utterances:
        if utterance.id in evidence_ids:
            labels.append(1)
        else:
            labels.append(0)
    return labels


def evidence_groups(ann: MeetingAnn) -> list[list[str]]:
    """The evidence IDs of each item, one group per item (items without evidence are skipped).

    A repeated ID inside one item is kept once. Groups may overlap: one utterance can support several items.
    """
    groups: list[list[str]] = []
    for item in _all_items(ann):
        group: list[str] = []
        for utt_id in item.evidence:
            if utt_id not in group:
                group.append(utt_id)
        if group:
            groups.append(group)
    return groups
