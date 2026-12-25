# D — Sequential writer with a ledger (T2)
Owner: Abo Dief

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** does carrying a ledger from chunk to chunk beat B0's writer on items whose evidence crosses a
chunk boundary, without creating duplicates?

**Build** (a new pipeline, e.g. `p2_ledger`):
- [x] Per chunk, in order: static prefix (task, scheme definitions, 3–4 hard examples, the operations) |
      ledger view | chunk.
- [x] The LLM returns **operations only** (`new_item`, `update`, `mention`, `cancel`, `link`); code checks them,
      assigns IDs, applies them to the ledger and logs every rejected operation. The model never writes the
      final JSON.
- [x] The ledger drops nothing: completed items stay (they are link targets and context for later items). The
      view shows open items in full.
- [ ] After the last chunk: closure (proposals still pending → no response).
- [ ] Retrieval and selection reused from T1 (task C) unchanged, so only the writer differs.
- [x] No dedup step at first: measure duplicates, fix them only if they show up.

**Measure** (dev at a 4K core, against T1 at the same setting): item recall by position; recall of items whose
evidence spans two chunks; duplicate rate by position in the meeting (recaps cluster at the end); share of
rejected operations.

**Limit on AMI:** AMI has no proposals and the schema has no proposal type, so the ledger's main job (a proposal
waiting for its reply across a chunk boundary) cannot be scored on AMI. Here the ledger is judged on decisions,
action items, problems and duplicates. Proposals need the new type in the schema, the evaluator, the prompt and
the `results.csv` columns, and are measured on our own meetings.

**Failure categories to start from:** duplicate from a missed mention · wrong item updated · pending proposal
never answered · operation rejected by the gates.

**Done when:** the comparison table, 20 failures read and counted, one paragraph on whether the ledger earns its
cost.

## Status
Writer built and tested without an LLM (`tests/test_ledger.py`, `tests/test_p2_ledger.py`). exp01 (ledger hidden) and
exp02 (ledger visible) ran on `pilot` and were read by hand, not scored. With the ledger, no topic is recorded twice and
changed decisions are corrected, but it finds no more gold items: 14 of the 17 gold items lost in exp02 are lost when the
model reads the chunk, not in the ledger's code or the checks. The quote check rejected real quotes; `tolerant_quotes` fixes
that (exp03), without finding more gold items. `items` v002 (exp04) did not bring back the gold items it aimed at, and topics
were repeated again, so `v001` stays.
**Next:** the exp03 setup on dev as the baseline, once the evaluator exists; then compare prompts there (`examples`, `update`).
The reasons are in [exp02](experiments/exp02_ledger_pilot/NOTE.md).

Waiting on: the evaluator and judge (task A) for any score; the shared chunk planner and token counter (task A), which
replace the stand-in `pipelines/chunks.py`; retrieval and selection (task C) for the final comparison.

Code: `src/agentda/ledger/` (operations, ledger and checks, view, settings), `src/agentda/pipelines/p2_ledger.py`.
Switches: `pipeline.ledger` in the config. Every optional prompt part is a versioned file named there; leaving it out
switches the part off in the prompt and in the code. `meta.json` holds the counts of applied and rejected operations.

**Tracing a predicted item**, all in the meeting's `pred_info` file (example: the first decision):
1. `output_ids["decisions"][0]` → its ledger ID, e.g. `D5`.
2. `events` with `item: D5`, or with `D5` in `changes` → every operation that made or changed it, with the values before
   and after, and the chunk.
3. `usage` with that `chunk` → `cache_key`; `.cache/llm/<cache_key>.json` has the full prompt and answer. After a run on
   Colab, copy `.cache/llm/` back together with the run folder.


**Shared with Yasser (task E):** T3 uses the same static prefix without the ledger view. Keep the prefix in
its own prompt files (`prompts/p2_prefix/{task,items,examples}/`, agreed). Runs have used `v001`, so a change is a
new version for both of you. `items/v002` was tried in exp04 and is not used further.

**Hard examples** in the prefix come from AMI teams that are in neither dev nor test, so no tuning data leaks
into the prompt.

## Decisions
- Operations returned by the LLM, applied by code — BooookScore: incremental updating keeps context across
  chunks, but a free-text running summary rewritten and compressed by the LLM lost early content and produced
  the most duplication (2.12 vs 1.18 errors per sentence). A structured ledger edited by code tests whether
  that decoupling removes the problem.
- Proposal and acceptance in different chunks stay one item — Lost in the Middle and our scheme: both
  utterances are its evidence.
- Notes carried outside the window — context engineering: structured notes let a problem raised early be linked
  to its resolution later.
- 4K core on AMI — an average dev meeting is about 14.7K tokens plain, so 4K gives about 4 chunks; at 8K the
  ledger would carry little. Revisit once T4 recommends a core size.
- Rendering: plain lines, plus one speaker list with roles per prompt — AMI action items name people by role, so the
  model needs the roles; a four-line list gives them without the 60% longer transcript of role + time.
- First version: AMI's three item types, no proposals — AMI has no gold for them (see the limit above). Closure is
  therefore not built: it would have nothing to close.
- `update` may change the description and a problem's status — a later chunk often makes an item more precise, and
  the description is what is scored. The old wording stays in the operation log.
- A quote that is not in the cited utterances is searched up to 5 utterances away; if found there, those utterances join
  the evidence, else the operation is rejected — in the first smoke run all 4 rejected quotes were real, and 3 were in
  a line close to the cited one (the model cites the "yeah" and quotes the statement).
- `tolerant_quotes` (off by default) gives a quote without an exact match a second look: words may be missing where the model
  wrote "...", and stutters may be repaired, but "no" and "not" are never skipped — all 5 quotes rejected in exp01 and exp02
  were real and only tidied up. Operations let in this way are marked `tolerated_quote` in `events`.
- Code logs its own changes too, not only the model's operations — a link that resolves a problem, or an utterance added by
  the quote check, changed items in the first runs of exp01 and exp02 without a trace.
- One bad operation is rejected alone, and a chunk that fails twice is skipped — one mistake must not cost a meeting.
- Reference run with the ledger hidden (exp01) — B0 reads the whole meeting, so B0 against the ledger would mix the
  effect of chunking with the effect of the ledger.
- Evidence = the utterances the writer cites, until task C's retrieval and selection exist — provisional, but it lets
  runs be scored.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp01](experiments/exp01_no_ledger_pilot/NOTE.md) | Reference: the same writer with the ledger hidden (pilot) | `2026-12-25_0104_exp01_no_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | 67 items, 9 repeated topics; 11 of 28 gold items found, 6 in part (read by hand) | run done, not scored |
| [exp02](experiments/exp02_ledger_pilot/NOTE.md) | Does showing the ledger remove duplicates across chunks (pilot)? | `2026-12-25_0104_exp02_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | 54 items, no repeated topics; 11 of 28 gold items found, 7 in part (read by hand) | run done, not scored |
| [exp03](experiments/exp03_tolerant_quotes_pilot/NOTE.md) | Does the tolerant quote check bring back the items exp02 lost (pilot)? | `2026-12-24_2347_exp03_tolerant_quotes_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | All 3 back, but the model leaves out 2 others later; 55 items, gold items found unchanged (read by hand) | run done, not scored |
| [exp04](experiments/exp04_items_v002_pilot/NOTE.md) | Do clearer item definitions bring back gold items recorded as another type (pilot)? | `2026-12-25_0006_exp04_items_v002_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | No: 1 of 5 targeted items, 3 repeated topics; 12 of 28 gold items found, 8 in part (read by hand) | run done, not scored |
