"""Tests for the ledger: operations, checks, view. Hand-written operations, no LLM."""

import json
from typing import Any

import pytest

from agentda.ledger.config import LedgerConfig
from agentda.ledger.ledger import Ledger
from agentda.ledger.operations import OperationName, parse_operations
from agentda.ledger.quotes import find_quote_nearby, normalise, quote_matches, quote_matches_tolerantly
from agentda.ledger.view import EMPTY_LEDGER, render_view
from agentda.pipelines.chunks import Chunk
from agentda.schema import Meeting

ALL_OPERATIONS: set[OperationName] = {"new_item", "update", "mention", "cancel", "link"}

CHUNK_1 = Chunk(
    number=1,
    lines=[],
    texts={
        "u1": "The battery cover keeps <disfmarker> uh falling off .",
        "u2": "We'll use a stronger clip .",
        "u3": "Yeah , okay .",
        "u4": "Bob , can you send the drawings ?",
    },
)
CHUNK_2 = Chunk(
    number=2,
    lines=[],
    texts={"u5": "The stronger clip , but only if it is cheap .", "u6": "I already sent the drawings ."},
)


def new_item(item_type: str, evidence: list[str], quote: str, desc: str, ref: str | None = None) -> dict[str, Any]:
    """A ``new_item`` operation as the model would write it."""
    return {"op": "new_item", "type": item_type, "evidence": evidence, "quote": quote, "desc": desc, "ref": ref}


def apply(ledger: Ledger, chunk: Chunk, *entries: dict[str, Any]) -> None:
    """Send operations through parsing and the ledger, the way the pipeline does."""
    operations, malformed = parse_operations(json.dumps({"operations": entries}))
    ledger.apply_answer(operations, malformed, chunk)


def rejections(ledger: Ledger) -> list[str | None]:
    """The reject reason of every logged operation, in order (``None`` = applied)."""
    reasons: list[str | None] = []
    for event in ledger.events:
        reasons.append(event.rejected)
    return reasons


@pytest.fixture
def ledger() -> Ledger:
    """A ledger after chunk 1: problem P1, decision D1, action item A1."""
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=True)
    apply(
        ledger,
        CHUNK_1,
        new_item("problem", ["u1"], "battery cover keeps falling off", "The battery cover falls off."),
        new_item("decision", ["u2", "u3"], "use a stronger clip", "The cover gets a stronger clip."),
        new_item("action_item", ["u4"], "can you send the drawings", "Bob will send the drawings."),
    )
    assert rejections(ledger) == [None, None, None]
    return ledger


# --- parsing --------------------------------------------------------------------------------------


def test_one_malformed_operation_does_not_cost_the_others() -> None:
    good = new_item("decision", ["u2"], "stronger clip", "A stronger clip.")
    bad = {"op": "new_item", "type": "proposal", "evidence": ["u2"], "quote": "clip", "desc": "A clip."}
    text = "```json\n" + json.dumps({"operations": [bad, good, "text"]}) + "\n```"
    operations, malformed = parse_operations(text)
    assert len(operations) == 1
    assert len(malformed) == 2


@pytest.mark.parametrize("text", ["no json", '{"operations": [', '{"items": []}', '{"operations": {}}'])
def test_unusable_answer_raises(text: str) -> None:
    with pytest.raises(ValueError):
        parse_operations(text)


# --- quotes ---------------------------------------------------------------------------------------


def test_normalise_drops_markers_fillers_and_punctuation() -> None:
    assert normalise("It's gonna be <vocalsound> uh D_V_D_ type , yeah .") == "its gonna be dvd type yeah"


def test_quote_may_run_over_two_cited_utterances() -> None:
    assert quote_matches("a stronger clip yeah", ["We'll use a stronger clip .", "Yeah , okay ."])


def test_quote_must_match_whole_words() -> None:
    assert not quote_matches("strong", ["We'll use a stronger clip ."])


def test_empty_quote_never_matches() -> None:
    assert not quote_matches("um .", ["um ."])


def test_quote_too_far_from_the_evidence_is_not_found() -> None:
    texts = {"u1": "We go with yellow ."}
    for number in range(2, 9):
        texts[f"u{number}"] = "Mm-hmm ."
    assert find_quote_nearby("go with yellow", ["u6"], texts) == ["u1"]  # 5 utterances away
    assert find_quote_nearby("go with yellow", ["u7"], texts) == []  # 6 utterances away


# --- applying operations --------------------------------------------------------------------------


def test_code_assigns_ids_per_type(ledger: Ledger) -> None:
    apply(ledger, CHUNK_2, new_item("decision", ["u5"], "only if it is cheap", "The clip must be cheap."))
    assert list(ledger.items) == ["P1", "D1", "A1", "D2"]
    assert ledger.items["D2"].first_chunk == 2


def test_quoted_utterance_joins_the_evidence() -> None:
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=True)
    apply(ledger, CHUNK_1, new_item("decision", ["u3"], "use a stronger clip", "A stronger clip."))
    assert ledger.items["D1"].evidence == ["u3", "u2"]


def test_quote_over_a_cited_and_an_uncited_utterance_adds_each_once() -> None:
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=True)
    apply(ledger, CHUNK_1, new_item("decision", ["u2"], "a stronger clip yeah okay", "A stronger clip."))
    assert ledger.items["D1"].evidence == ["u2", "u3"]


def test_update_changes_wording_and_adds_evidence(ledger: Ledger) -> None:
    desc = "The cover gets a stronger clip if it is cheap."
    apply(ledger, CHUNK_2, {"op": "update", "item": "D1", "evidence": ["u5"], "quote": "only if", "desc": desc})
    assert ledger.items["D1"].desc == desc
    assert ledger.items["D1"].evidence == ["u2", "u3", "u5"]


def test_mention_only_adds_evidence(ledger: Ledger) -> None:
    before = ledger.items["D1"].desc
    apply(ledger, CHUNK_2, {"op": "mention", "item": "D1", "evidence": ["u5"], "quote": "the stronger clip"})
    assert ledger.items["D1"].desc == before
    assert ledger.items["D1"].evidence == ["u2", "u3", "u5"]


def test_cancelled_item_stays_in_the_ledger_but_not_in_the_output(ledger: Ledger) -> None:
    cancel = {"op": "cancel", "item": "A1", "evidence": ["u6"], "quote": "already sent", "reason": "done_in_meeting"}
    apply(ledger, CHUNK_2, cancel)
    assert ledger.items["A1"].status == "cancelled"
    ann = ledger.to_ann(Meeting(id="TOY01a", source="toy", utterances=[]))
    assert ann.action_items == []
    assert len(ann.decisions) == 1


def test_link_by_ref_resolves_the_problem(ledger: Ledger) -> None:
    apply(
        ledger,
        CHUNK_2,
        new_item("decision", ["u5"], "only if it is cheap", "The clip must be cheap.", ref="new1"),
        {"op": "link", "source": "new1", "kind": "resolves", "target": "P1"},
    )
    assert ledger.links[0].source == "D2"
    assert ledger.items["P1"].status == "resolved"


# --- rejecting operations -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ({"op": "mention", "item": "D9", "evidence": ["u5"], "quote": "clip"}, "unknown_item"),
        ({"op": "mention", "item": "D1", "evidence": ["u2"], "quote": "clip"}, "no_valid_evidence"),
        ({"op": "mention", "item": "D1", "evidence": ["u5"], "quote": "a red clip"}, "quote_not_found"),
        ({"op": "update", "item": "D1", "evidence": ["u5"], "quote": "clip"}, "no_change"),
        ({"op": "update", "item": "D1", "evidence": ["u5"], "quote": "clip", "status": "resolved"}, "not_allowed"),
        ({"op": "link", "source": "P1", "kind": "resolves", "target": "D1"}, "not_allowed"),
        ({"op": "mention", "item": "D1"}, "malformed"),
    ],
)
def test_bad_operation_is_logged_and_changes_nothing(ledger: Ledger, entry: dict[str, Any], reason: str) -> None:
    before = render_view(ledger)
    evidence_before = list(ledger.items["D1"].evidence)
    apply(ledger, CHUNK_2, entry)
    assert rejections(ledger)[-1] == reason
    assert render_view(ledger) == before
    assert ledger.items["D1"].evidence == evidence_before


def test_cancelled_item_accepts_no_operation(ledger: Ledger) -> None:
    cancel = {"op": "cancel", "item": "A1", "evidence": ["u6"], "quote": "already sent", "reason": "done_in_meeting"}
    apply(ledger, CHUNK_2, cancel, {"op": "mention", "item": "A1", "evidence": ["u6"], "quote": "the drawings"})
    assert rejections(ledger)[-2:] == [None, "cancelled_item"]


def test_repeated_link_is_rejected(ledger: Ledger) -> None:
    link = {"op": "link", "source": "D1", "kind": "resolves", "target": "P1"}
    apply(ledger, CHUNK_2, link, link)
    assert rejections(ledger)[-2:] == [None, "no_change"]


def test_operation_switched_off_is_rejected() -> None:
    ledger = Ledger(enabled={"new_item"}, check_quotes=True)
    apply(
        ledger,
        CHUNK_1,
        new_item("decision", ["u2"], "stronger clip", "A stronger clip."),
        {"op": "mention", "item": "D1", "evidence": ["u3"], "quote": "okay"},
    )
    assert rejections(ledger) == [None, "disabled"]


def test_quote_check_can_be_switched_off() -> None:
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=False)
    apply(ledger, CHUNK_1, new_item("decision", ["u2"], "invented words", "A stronger clip."))
    assert rejections(ledger) == [None]


def test_invalid_evidence_ids_are_dropped_and_counted() -> None:
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=True)
    apply(ledger, CHUNK_1, new_item("decision", ["u2", "u99"], "stronger clip", "A stronger clip."))
    assert ledger.items["D1"].evidence == ["u2"]
    assert ledger.n_invalid_ids == 1


# --- view -----------------------------------------------------------------------------------------


def test_view_of_an_empty_ledger() -> None:
    assert render_view(Ledger(enabled=ALL_OPERATIONS, check_quotes=True)) == EMPTY_LEDGER


def test_view_shows_every_item_with_state_and_links(ledger: Ledger) -> None:
    apply(
        ledger,
        CHUNK_2,
        {"op": "link", "source": "D1", "kind": "resolves", "target": "P1"},
        {"op": "cancel", "item": "A1", "evidence": ["u6"], "quote": "already sent", "reason": "done_in_meeting"},
    )
    assert render_view(ledger).splitlines() == [
        "P1 [problem, resolved by D1]: The battery cover falls off.",
        "D1 [decision]: The cover gets a stronger clip.",
        "A1 [action item, cancelled]: Bob will send the drawings.",
    ]


# --- config ---------------------------------------------------------------------------------------


def test_new_item_is_required() -> None:
    with pytest.raises(ValueError, match="new_item"):
        LedgerConfig(prefix=[], operations={"mention": "m.md"}, view="v.md")


def test_other_operations_need_the_view() -> None:
    with pytest.raises(ValueError, match="view"):
        LedgerConfig(prefix=[], operations={"new_item": "n.md", "mention": "m.md"})


# --- history --------------------------------------------------------------------------------------


def test_update_logs_what_it_changed(ledger: Ledger) -> None:
    new_desc = "The cover gets a stronger clip if it is cheap."
    apply(
        ledger,
        CHUNK_2,
        {"op": "update", "item": "D1", "evidence": ["u5"], "quote": "only if it is cheap", "desc": new_desc},
    )

    changes = ledger.events[-1].changes
    assert len(changes) == 2
    assert changes[0].model_dump() == {
        "item": "D1",
        "field": "desc",
        "before": "The cover gets a stronger clip.",
        "after": new_desc,
    }
    assert changes[1].model_dump() == {
        "item": "D1",
        "field": "evidence",
        "before": ["u2", "u3"],
        "after": ["u2", "u3", "u5"],
    }


def test_link_logs_that_it_resolved_the_problem(ledger: Ledger) -> None:
    apply(ledger, CHUNK_2, {"op": "link", "source": "D1", "kind": "resolves", "target": "P1"})

    changes = ledger.events[-1].changes
    assert len(changes) == 1
    assert changes[0].model_dump() == {"item": "P1", "field": "status", "before": "open", "after": "resolved"}


def test_rejected_operation_logs_no_change(ledger: Ledger) -> None:
    apply(
        ledger,
        CHUNK_2,
        {"op": "update", "item": "D1", "evidence": ["u5"], "quote": "never said this", "desc": "Something else."},
    )

    assert ledger.events[-1].rejected == "quote_not_found"
    assert ledger.events[-1].changes == []
    assert ledger.items["D1"].desc == "The cover gets a stronger clip."


def test_evidence_added_by_the_quote_check_is_logged() -> None:
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=True)
    # The model quotes u2 but cites only the "yeah" in u3.
    apply(ledger, CHUNK_1, new_item("decision", ["u3"], "use a stronger clip", "A stronger clip."))

    assert ledger.events[0].evidence_from_quote == ["u2"]
    assert ledger.items["D1"].evidence == ["u3", "u2"]


# --- tolerant quotes ------------------------------------------------------------------------------

FEATURE = "if you can add the feature , okay , for your uh fabric whatever in your outline design okay , with unbreakable ,"


@pytest.mark.parametrize(
    ("quote", "text"),
    [
        # The five quotes that the exact check rejected in exp01 and exp02.
        ("add the feature ... unbreakable", FEATURE),
        ("add the feature ... in your outline design", FEATURE),
        ("remote control ... can be for like universal", "This remote control , okay , it can be for like universal ,"),
        ("if they meant only use only for television", "if they meant o onl use only for television as in not"),
        ("a light under the under the numbers", "make uh a light under the under the n under the numbers ?"),
    ],
)
def test_tidied_up_quotes_match_only_tolerantly(quote: str, text: str) -> None:
    assert not quote_matches(quote, [text])
    assert quote_matches_tolerantly(quote, [text])


@pytest.mark.parametrize(
    ("quote", "text"),
    [
        ("add the feature ... waterproof", FEATURE),  # second part is invented
        ("unbreakable ... add the feature", FEATURE),  # wrong order
        ("add the feature in your outline design", FEATURE),  # words left out without "..."
        ("we will use buttons", "We will not use buttons ."),  # a skipped "not" would turn the meaning around
        ("use normal buttons", "Use no normal buttons ."),  # "no" is not a cut-off "normal"
        ("...", FEATURE),  # no words at all
        ("first ... last", "first " + "word " * 21 + "last"),  # 21 words left out, the limit is 20
    ],
)
def test_invented_quotes_do_not_match_tolerantly(quote: str, text: str) -> None:
    assert not quote_matches_tolerantly(quote, [text])


def test_tolerated_quote_is_accepted_and_logged_only_with_the_switch() -> None:
    operation = new_item("problem", ["u1"], "battery cover ... falling off", "The battery cover falls off.")

    strict = Ledger(enabled=ALL_OPERATIONS, check_quotes=True)
    apply(strict, CHUNK_1, operation)
    assert rejections(strict) == ["quote_not_found"]
    assert not strict.events[0].tolerated_quote

    tolerant = Ledger(enabled=ALL_OPERATIONS, check_quotes=True, tolerant_quotes=True)
    apply(tolerant, CHUNK_1, operation)
    assert rejections(tolerant) == [None]
    assert tolerant.events[0].tolerated_quote


def test_exact_quote_is_not_logged_as_tolerated() -> None:
    ledger = Ledger(enabled=ALL_OPERATIONS, check_quotes=True, tolerant_quotes=True)
    apply(ledger, CHUNK_1, new_item("decision", ["u2"], "use a stronger clip", "A stronger clip."))

    assert rejections(ledger) == [None]
    assert not ledger.events[0].tolerated_quote
