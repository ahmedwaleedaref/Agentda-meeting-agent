"""Gold targets for the selector, from a meeting's gold items.

- ``selector_labels``: one 0/1 per utterance, 1 if the utterance is evidence for any item
  (the union of evidence over ``ITEM_TYPES``). This is what S1 is trained and scored on.
- ``evidence_groups``: the evidence of each item as one group, kept apart. Used for recall by distance,
  pair recall, and later as S2's gold.
"""

from agentda.loaders.ami import validate_ann
from agentda.schema import Meeting, MeetingAnn
from agentda.schema.meeting_ann import ITEM_TYPES


def selector_labels(meeting: Meeting, ann: MeetingAnn) -> dict[str, int]:
    """Map every utterance ID of ``meeting`` to 1 if it is evidence for any item in ``ann``, else 0.

    Raises ``ValueError`` (from ``validate_ann``) if ``ann`` is for another meeting or cites an unknown ID.
    """
    validate_ann(ann, meeting)
    labels: dict[str, int] = {}
    for utterance in meeting.utterances:
        labels[utterance.id] = 0
    for item_type in ITEM_TYPES:
        items = getattr(ann, item_type)  # e.g. ann.decisions
        for item in items:
            for evidence_id in item.evidence:
                labels[evidence_id] = 1
    return labels


def evidence_groups(ann: MeetingAnn) -> list[tuple[str, list[str]]]:
    """The evidence of each item as ``(item_type, utterance IDs)``, in ``ITEM_TYPES`` order.

    Items with no evidence are skipped. A repeated ID inside one item is kept once. Groups may overlap.
    """
    groups: list[tuple[str, list[str]]] = []
    for item_type in ITEM_TYPES:
        items = getattr(ann, item_type)
        for item in items:
            members: list[str] = []
            for evidence_id in item.evidence:
                if evidence_id not in members:
                    members.append(evidence_id)
            if members:
                groups.append((item_type, members))
    return groups
