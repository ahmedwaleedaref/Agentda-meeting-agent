"""Standard pipeline: one zero-shot LLM call over the whole meeting.

render transcript -> fill prompt -> chat -> parse (retry once on failure) -> map IDs back.
"""

from pathlib import Path
from typing import Any

from agentda.llm.client import Message, chat
from agentda.pipelines.common import map_ids_back, parse_output, render_transcript
from agentda.runs import RunConfig
from agentda.schema import Meeting, MeetingAnn

# Sent after an unparseable answer. The retry has different messages than the first call, so
# the cache does not return the same broken answer. Changing this text changes results:
# treat a change like a new prompt version.
RETRY_MESSAGE = (
    "Your answer could not be used: {error}\n"
    "Return only the JSON object in the required format, with no other text."
)


def build_prompt(template: str, transcript: str) -> str:
    """Fill the ``{transcript}`` placeholder of the prompt template.

    Uses ``str.replace``, not ``str.format``: the template contains JSON braces.
    """
    if "{transcript}" not in template:
        raise ValueError("prompt template has no {transcript} placeholder")
    return template.replace("{transcript}", transcript)


def _failure_message(attempt: int, error: ValueError, finish_reason: str | None) -> str:
    message = f"attempt {attempt}: {error}"
    if finish_reason == "length":
        message += " (output cut off at max_tokens)"
    return message


def run(meeting: Meeting, cfg: RunConfig) -> tuple[MeetingAnn, dict[str, Any]]:
    """Extract items from one meeting.

    Never raises on bad model output: after one retry it returns an empty ``MeetingAnn`` and
    records the failure in ``info``. Returns ``(ann, info)``; ``info`` has ``failures``
    (list of error messages), ``n_invalid_ids`` and ``usage`` (one entry per LLM call).
    ``ann.id`` is always ``meeting.id``. API errors (after the client's retries) are raised.
    """
    template = Path(cfg.pipeline.prompt).read_text(encoding="utf-8")
    transcript, id_map = render_transcript(meeting, cfg.pipeline.speaker_info, cfg.pipeline.show_time)
    messages: list[Message] = [{"role": "user", "content": build_prompt(template, transcript)}]

    failures: list[str] = []
    usage_list: list[dict[str, Any]] = []
    empty_ann = MeetingAnn(id=meeting.id, source=meeting.source)

    text, usage = chat(messages, cfg.llm)
    usage_list.append(usage)
    try:
        parsed = parse_output(text)
    except ValueError as error:
        failures.append(_failure_message(1, error, usage["finish_reason"]))
        retry_messages: list[Message] = list(messages)
        retry_messages.append({"role": "assistant", "content": text})
        retry_messages.append({"role": "user", "content": RETRY_MESSAGE.format(error=error)})

        text, usage = chat(retry_messages, cfg.llm)
        usage_list.append(usage)
        try:
            parsed = parse_output(text)
        except ValueError as retry_error:
            message = _failure_message(2, retry_error, usage["finish_reason"])
            failures.append(message + "; prediction left empty")
            info = {"failures": failures, "n_invalid_ids": 0, "usage": usage_list}
            return empty_ann, info

    ann = MeetingAnn(
        id=meeting.id,
        source=meeting.source,
        action_items=parsed["action_items"],
        decisions=parsed["decisions"],
        problems=parsed["problems"],
    )
    ann, n_invalid = map_ids_back(ann, id_map)
    info = {"failures": failures, "n_invalid_ids": n_invalid, "usage": usage_list}
    return ann, info
