"""P2 sequential writer: read the meeting chunk by chunk and keep the items in a ledger.

for each chunk: ledger view + chunk -> prompt -> chat -> operations -> check and apply -> ledger
after the last chunk: merge duplicates (optional) -> ledger -> MeetingAnn

With the ledger view switched off, every chunk is written on its own: this is the parallel writer of
task E, whose merge step is ``merge_model``.

Evidence is the utterances the writer cites. It is provisional until the retrieval and selection
stages of task C exist.
"""

from typing import Any

from agentda.ledger.config import LedgerConfig
from agentda.ledger.entailment import load_model
from agentda.ledger.ledger import Ledger
from agentda.ledger.merge import ComparedPair, find_owner_words, merge_duplicates
from agentda.ledger.operations import MalformedOperation, Operation, parse_operations
from agentda.ledger.view import render_view
from agentda.llm.client import LLMConfig, Message, chat
from agentda.pipelines.chunks import Chunk, plan_chunks
from agentda.pipelines.common import map_ids_back, render_transcript, speaker_label
from agentda.prompts import fill_template, join_prompts, read_prompt
from agentda.runs import RunConfig
from agentda.schema import Meeting, MeetingAnn

MAX_ATTEMPTS = 2

# Sent after an unusable answer. Changing this text changes results: treat it like a prompt version.
RETRY_MESSAGE = (
    "Your answer could not be used: {error}\n"
    'Return only the JSON object {{"operations": [...]}} in the required format, with no other text.'
)


def run(meeting: Meeting, cfg: RunConfig) -> tuple[MeetingAnn, dict[str, Any]]:
    """Extract items from one meeting.

    Never raises on bad model output: a chunk whose answer cannot be parsed twice is recorded in
    ``info["failures"]`` and skipped, and the next chunks still run. API errors are raised.
    Returns ``(ann, info)``; besides the usual keys, ``info`` has ``counts`` (summed over meetings in
    meta.json), the ledger's record (see ``ledger_record``) and ``entailed_pairs`` (merged pairs, and pairs
    in which only one item entails the other). Every entry of ``info["usage"]`` names the chunk and the
    attempt of that model call.
    """
    settings = cfg.pipeline.ledger
    if settings is None:
        raise ValueError("pipeline p2_ledger needs a pipeline.ledger section in the config")
    if settings.merge_model is not None:
        load_model(settings.merge_model)  # fail before the first LLM call if it is missing; loaded once per run

    transcript, id_map = render_transcript(meeting, cfg.pipeline.speaker_info, cfg.pipeline.show_time)

    texts: dict[str, str] = {}  # short ID -> utterance text
    for short_id, utterance in zip(id_map, meeting.utterances, strict=True):
        texts[short_id] = utterance.text

    chunks = plan_chunks(transcript.splitlines(), texts, settings.chunk_tokens)

    ledger = Ledger(
        enabled=set(settings.operations),
        check_quotes=settings.check_quotes,
        tolerant_quotes=settings.tolerant_quotes,
    )
    template = read_prompt(cfg.pipeline.prompt)
    speakers = render_speakers(meeting)

    failures: list[str] = []
    usage: list[dict[str, Any]] = []

    for chunk in chunks:
        prompt = build_prompt(template, settings, speakers, ledger, chunk, len(chunks))
        operations, malformed, errors = ask_for_operations(prompt, cfg.llm, chunk.number, usage)

        for error in errors:
            failures.append(f"chunk {chunk.number}, {error}")

        ledger.apply_answer(operations, malformed, chunk)

    entailed_pairs: list[ComparedPair] = []
    if settings.merge_model is not None:
        items = list(ledger.items.values())
        entailed_pairs = merge_duplicates(items, find_owner_words(meeting), settings.merge_model)

    ann, _n_unmapped = map_ids_back(ledger.to_ann(meeting), id_map)
    info: dict[str, Any] = {
        "failures": failures,
        "n_invalid_ids": ledger.n_invalid_ids,
        "usage": usage,
        "counts": count_operations(ledger, len(chunks)),
    }
    info.update(ledger_record(ledger, chunks))
    info["entailed_pairs"] = []
    for pair in entailed_pairs:
        info["entailed_pairs"].append(pair.model_dump())
    return ann, info


def render_speakers(meeting: Meeting) -> str:
    """One line per speaker with the role, e.g. ``- B, Project Manager``, in alphabetical order."""
    lines: set[str] = set()
    for utterance in meeting.utterances:
        lines.add(f"- {speaker_label(utterance, speaker_info=True)}")
    return "\n".join(sorted(lines))


def build_prompt(
    template: str, settings: LedgerConfig, speakers: str, ledger: Ledger, chunk: Chunk, n_chunks: int
) -> str:
    """Fill the template for one chunk. Parts that are switched off become empty text."""
    speakers_part = ""
    if settings.speakers is not None:
        speakers_part = fill_template(read_prompt(settings.speakers), {"speakers": speakers})

    ledger_part = ""
    if settings.view is not None:
        ledger_part = fill_template(read_prompt(settings.view), {"ledger": render_view(ledger)})

    values = {
        "prefix": join_prompts(settings.prefix),
        "operations": join_prompts(list(settings.operations.values())),
        "speakers_part": speakers_part,
        "ledger_part": ledger_part,
        "chunk_number": str(chunk.number),
        "n_chunks": str(n_chunks),
        "chunk": "\n".join(chunk.lines),
    }
    return fill_template(template, values)


def ask_for_operations(
    prompt: str, llm: LLMConfig, chunk_number: int, usage: list[dict[str, Any]]
) -> tuple[list[Operation], list[MalformedOperation], list[str]]:
    """Call the model, with one retry if the answer cannot be parsed. Adds each call to ``usage``.

    Returns ``(operations, malformed, errors)``; there are no operations if both attempts failed.
    """
    messages: list[Message] = [{"role": "user", "content": prompt}]
    errors: list[str] = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        text, call_usage = chat(messages, llm)

        call_record: dict[str, Any] = {"chunk": chunk_number, "attempt": attempt}
        call_record.update(call_usage)
        usage.append(call_record)

        try:
            operations, malformed = parse_operations(text)
            return operations, malformed, errors
        except ValueError as error:
            message = f"attempt {attempt}: {error}"
            if call_usage["finish_reason"] == "length":
                message += " (output cut off at max_tokens)"
            errors.append(message)

            # Show the model its own answer and what was wrong with it, then try again.
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": RETRY_MESSAGE.format(error=error)})

    return [], [], errors


def count_operations(ledger: Ledger, n_chunks: int) -> dict[str, int]:
    """Counts for meta.json: chunks, items (merged ones included), proposed operations, applied per type,
    rejected per reason."""
    n_merged = 0
    for item in ledger.items.values():
        if item.merged_into is not None:
            n_merged += 1

    counts = {
        "chunks": n_chunks,
        "items": len(ledger.items),
        "merged": n_merged,
        "operations": len(ledger.events),
        "rejected": 0,
    }

    for event in ledger.events:
        if event.rejected is None:
            key = f"applied_{event.operation['op']}"
        else:
            counts["rejected"] += 1
            key = f"rejected_{event.rejected}"
        counts[key] = counts.get(key, 0) + 1

        if event.tolerated_quote:
            counts["tolerated_quotes"] = counts.get("tolerated_quotes", 0) + 1

    return counts


def ledger_record(ledger: Ledger, chunks: list[Chunk]) -> dict[str, Any]:
    """The ledger's final state and history as plain data, for ``pred_info`` and error analysis.

    To trace a predicted item: ``output_ids`` gives its ledger ID, ``events`` the operations on that ID
    with their chunk, and ``usage`` the model call of that chunk.
    """
    chunk_records: list[dict[str, Any]] = []
    for chunk in chunks:
        short_ids = list(chunk.texts)
        chunk_records.append({"number": chunk.number, "first": short_ids[0], "last": short_ids[-1]})

    item_records: list[dict[str, Any]] = []
    for item in ledger.items.values():
        item_records.append(item.model_dump())

    link_records: list[dict[str, Any]] = []
    for link in ledger.links:
        link_records.append(link.model_dump())

    event_records: list[dict[str, Any]] = []
    for event in ledger.events:
        event_records.append(event.model_dump(exclude_none=True))

    return {
        "chunks": chunk_records,
        "items": item_records,
        "output_ids": ledger.output_ids(),
        "links": link_records,
        "events": event_records,
    }
