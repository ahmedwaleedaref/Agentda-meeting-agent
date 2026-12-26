"""Settings of the ledger writer: which prompt pieces it uses and which parts are switched on."""

from pydantic import BaseModel, Field, model_validator

from agentda.ledger.operations import OperationName


class LedgerConfig(BaseModel):
    """``pipeline.ledger`` in a run config.

    An optional part is switched on by naming its prompt file and switched off by leaving it out, so
    the prompt and the code always agree on what is allowed.
    """

    prefix: list[str]  # prompt files, joined in this order; the same text on every call
    operations: dict[OperationName, str]  # operation -> prompt file that explains it
    speakers: str | None = None  # prompt file that introduces the speaker list; None = no list
    view: str | None = None  # prompt file that introduces the ledger; None = the model does not see it
    check_quotes: bool = True  # reject an operation whose quote is not in the utterances it cites
    tolerant_quotes: bool = False  # with check_quotes: also accept real quotes with "..." or a repaired stutter
    chunk_tokens: int = Field(default=4000, gt=0)
    merge_model: str | None = None  # entailment model that merges duplicates after the last chunk; None = no merging

    @model_validator(mode="after")
    def _operations_fit_the_view(self) -> "LedgerConfig":
        """The writer needs ``new_item``; every other operation needs a ledger the model can see."""
        if "new_item" not in self.operations:
            raise ValueError("ledger.operations must include new_item")
        if self.view is None and len(self.operations) > 1:
            raise ValueError("operations other than new_item need ledger.view: the model must see the item IDs")
        return self

    def prompt_files(self) -> list[str]:
        """Every prompt file these settings use, in the order it appears in the prompt."""
        files = list(self.prefix)
        files.extend(self.operations.values())
        if self.speakers is not None:
            files.append(self.speakers)
        if self.view is not None:
            files.append(self.view)
        return files
