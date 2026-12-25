"""P2-B0, the simplest multi-stage pipeline.

writer (one LLM call, items without evidence) -> BM25 menu per item (no LLM) -> selection (one LLM call per item,
only from its menu) -> original IDs. Items without evidence are kept; ``pred_info`` says why they have none.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agentda.llm.client import Message, chat
from agentda.pipelines.common import parse_output, render_transcript
from agentda.pipelines.standard import RETRY_MESSAGE, build_prompt
from agentda.retrieval import build_index, rank_lines
from agentda.runs import RunConfig
from agentda.schema import Meeting, MeetingAnn
from agentda.schema.meeting_ann import ITEM_TYPES


class Selection(BaseModel):
    """The JSON object the selection call must return."""

    evidence: list[str]


def parse_selection(text: str) -> list[str]:
    """Short IDs from the model's JSON answer; text around the JSON is ignored. Raises ``ValueError`` if unusable."""
    return Selection.model_validate_json(text[text.find("{") : text.rfind("}") + 1]).evidence


def type_label(item_type: str) -> str:
    """Name of an item type in the selection prompt."""
    if item_type == "action_items":
        return "action item"
    elif item_type == "decisions":
        return "decision"
    elif item_type == "problems":
        return "problem"
    raise ValueError(f"unknown item type: {item_type!r}")


def ask(prompt: str, parse: Callable[[str], Any], step: str, cfg: RunConfig, info: dict[str, Any]) -> Any | None:
    """Call the model and parse its answer; ask once more if it is unusable. ``None`` if both answers fail."""
    messages: list[Message] = [{"role": "user", "content": prompt}]
    for attempt in (1, 2):
        text, usage = chat(messages, cfg.llm)
        info["usage"].append(usage)
        try:
            return parse(text)
        except ValueError as error:
            info["failures"].append(f"{step}, attempt {attempt} ({usage['finish_reason']}): {error}")
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": RETRY_MESSAGE.format(error=error)})
    return None


def run(meeting: Meeting, cfg: RunConfig) -> tuple[MeetingAnn, dict[str, Any]]:
    """Write items for one meeting, then find evidence for each. Never raises on bad model output.

    ``info`` has ``failures``, ``n_invalid_ids`` (picked IDs that are not in the menu), ``usage`` (one entry per LLM
    call) and ``items``: per item its menu (original IDs, best match first), the picked IDs and a ``status``:
    ``supported``, ``none_picked``, ``empty_menu`` or ``failed`` (no usable answer).
    """
    if cfg.pipeline.select_prompt is None:
        raise ValueError("pipeline p2_b0 needs pipeline.select_prompt")
    select_template = Path(cfg.pipeline.select_prompt).read_text(encoding="utf-8")
    transcript, id_map = render_transcript(meeting, cfg.pipeline.speaker_info, cfg.pipeline.show_time)
    lines = transcript.split("\n")
    index = build_index(meeting)
    info: dict[str, Any] = {"failures": [], "n_invalid_ids": 0, "usage": [], "items": []}

    writer_prompt = build_prompt(Path(cfg.pipeline.prompt).read_text(encoding="utf-8"), transcript)
    written = ask(writer_prompt, parse_output, "writer", cfg, info)
    if written is None:
        return MeetingAnn(id=meeting.id, source=meeting.source), info

    for item_type in ITEM_TYPES:
        for number, item in enumerate(written[item_type]):
            menu = rank_lines(index, meeting, item["desc"])[: cfg.pipeline.menu_size]
            menu_lines: list[str] = []
            menu_ids: dict[str, str] = {}
            for line, (short_id, original_id) in zip(lines, id_map.items(), strict=True):
                if original_id in menu:
                    menu_lines.append(line)
                    menu_ids[short_id] = original_id

            evidence: list[str] = []
            if not menu:
                status = "empty_menu"
            else:
                prompt = select_template.replace("{item_type}", type_label(item_type))
                prompt = prompt.replace("{desc}", item["desc"]).replace("{menu}", "\n".join(menu_lines))
                picked = ask(prompt, parse_selection, f"selection {item_type}[{number}]", cfg, info)
                if picked is None:
                    status = "failed"
                else:
                    for short_id in picked:
                        if short_id not in menu_ids:
                            info["n_invalid_ids"] += 1
                        elif menu_ids[short_id] not in evidence:
                            evidence.append(menu_ids[short_id])
                    if evidence:
                        status = "supported"
                    else:
                        status = "none_picked"

            item["evidence"] = evidence
            info["items"].append(
                {"type": item_type, "desc": item["desc"], "menu": menu, "evidence": evidence, "status": status}
            )

    ann = MeetingAnn(
        id=meeting.id,
        source=meeting.source,
        action_items=written["action_items"],
        decisions=written["decisions"],
        problems=written["problems"],
    )
    return ann, info
