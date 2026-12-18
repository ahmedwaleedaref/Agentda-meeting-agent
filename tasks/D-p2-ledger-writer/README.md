# D — Sequential writer with a ledger (T2)
Owner: Abo Dief

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** does carrying a ledger from chunk to chunk beat B0's writer on items whose evidence crosses a
chunk boundary, without creating duplicates?

**Build** (a new pipeline, e.g. `p2_ledger`):
- [ ] Per chunk, in order: static prefix (task, scheme definitions, 3–4 hard examples, the operations) |
      ledger view | chunk.
- [ ] The LLM returns **operations only** (`new_item`, `update`, `mention`, `cancel`, `link`); code checks them,
      assigns IDs, applies them to the ledger and logs every rejected operation. The model never writes the
      final JSON.
- [ ] The ledger drops nothing: completed items stay (they are link targets and context for later items). The
      view shows open items in full.
- [ ] After the last chunk: closure (proposals still pending → no response).
- [ ] Retrieval and selection reused from T1 (task C) unchanged, so only the writer differs.
- [ ] No dedup step at first: measure duplicates, fix them only if they show up.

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
Not started. Waiting on T0 for the chunk planner (core size and overlap as config options) and the evaluator.

**First step, plain Python with unit tests:** the operation types (Pydantic models), the ledger, the code checks
that accept or reject each operation (unknown item ID, update of a cancelled item, link to a missing item, …),
and the ledger view. Test them with hand-written operations, no LLM. Then draft the prompt and run it on
`pilot`, chunked by hand until the planner lands.

**Shared with Yasser (task E):** T3 uses the same static prefix without the ledger view. Keep the prefix in
its own prompt file (e.g. `prompts/p2_prefix/v001.md`) and agree on it together; after a run uses it, a change
is a new version for both of you.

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
- Rendering: _to decide_ (see the overview; role + time give about 50% more chunks).

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
