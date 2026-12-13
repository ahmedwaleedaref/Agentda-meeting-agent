"""LLM judge: do a gold item and a predicted item describe the same thing?

The judge runs through ``llm/client.py``, so its answers are cached. Its config (model, prompt)
is separate from the extraction config, so the judge stays fixed while extraction models change.
"""

from pydantic import BaseModel

from agentda.llm.client import LLMConfig
from agentda.schema.meeting_ann import Item


class JudgeConfig(BaseModel):
    """Judge model and prompt (prompt has ``{item_type}``, ``{gold}`` and ``{pred}`` placeholders)."""

    llm: LLMConfig
    prompt: str  # path to the judge prompt, e.g. prompts/judge/v001.md
    matching: str = "greedy"  # matching method; only "greedy" exists for now


def is_match(gold_item: Item, pred_item: Item, item_type: str, cfg: JudgeConfig) -> bool:
    """Ask the judge whether two descriptions refer to the same item; answer must be ``yes`` or ``no``."""
    raise NotImplementedError
