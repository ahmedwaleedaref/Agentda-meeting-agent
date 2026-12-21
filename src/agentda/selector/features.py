"""Speaker features for the sequence layer.

AMI roles (PM, ME, UI, ID) are never used: they would teach shortcuts ("PM utterances are decisions")
that break on our own meetings. Instead each speaker gets an index by order of first appearance.
"""

from agentda.schema import Meeting


def speaker_indices(meeting: Meeting, max_speakers: int) -> list[int]:
    """Per utterance, the index of its speaker by first appearance in the meeting (0, 1, 2, ...).

    Raises ``ValueError`` if the meeting has more than ``max_speakers`` speakers.
    """
    index_of: dict[str, int] = {}
    indices: list[int] = []
    for utterance in meeting.utterances:
        if utterance.speaker not in index_of:
            index_of[utterance.speaker] = len(index_of)
        indices.append(index_of[utterance.speaker])
    if len(index_of) > max_speakers:
        raise ValueError(f"{meeting.id}: {len(index_of)} speakers, more than max_speakers = {max_speakers}")
    return indices


def same_as_previous(meeting: Meeting) -> list[int]:
    """Per utterance, 1 if its speaker is the speaker of the previous utterance, else 0 (the first is 0)."""
    flags: list[int] = []
    previous: str | None = None
    for utterance in meeting.utterances:
        if utterance.speaker == previous:
            flags.append(1)
        else:
            flags.append(0)
        previous = utterance.speaker
    return flags
