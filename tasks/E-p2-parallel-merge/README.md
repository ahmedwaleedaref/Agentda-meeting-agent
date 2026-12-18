# E — Parallel chunks + merge (T3)
Owner: Yasser

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** do independent chunks plus a merge step beat B0's writer, and compared with T2 (task D), do they
trade fewer duplicates for more contradictions?

**Build** (a new pipeline, e.g. `p2_parallel`):
- [ ] The same prompt prefix as T2, without the ledger view; each chunk is written on its own.
- [ ] **Merge step = pre-evidence dedup:** code merges items of the same type with shared or adjacent anchors;
      unclear clusters go to one capped LLM call ("same item or different?").
- [ ] Retrieval and selection reused from T1 (task C) unchanged.
- [ ] Switch: cut chunks at topic shifts instead of a fixed size, to see if it reduces split exchanges.
- [ ] Switch: chunk overlap (0 vs about 1K tokens, read-only), tested here first, since independent chunks are
      where overlap should matter.
- [ ] Conflict adjudication only if the contradiction count below shows it is needed.

**Measure** (same split and 4K core as T2): everything T2 measures, plus contradictions counted by code rules:
an agreed decision with no accepted proposal; a resolved issue with no decision; a proposal left at no response
whose reply sits in the next chunk. (The proposal rules need our own meetings; on AMI, count what the three
AMI types allow.)

**Failure categories to start from:** exchange split across chunks · duplicate the merge missed · two different
items wrongly merged · contradiction left in the output.

**Done when:** the comparison table with T1 and T2, 20 failures read and counted, one paragraph on which writer
to keep and why.

## Status
Not started. Waiting on T0 for the chunk planner and the evaluator.

**First step, plain Python with unit tests:** the merge rules (same type + shared anchor utterance → merge;
same type + adjacent anchors → candidate for the LLM check), tested on hand-made items with no LLM. Then the
parallel runner: write each chunk independently, collect the items, merge. Try it on `pilot`, chunked by hand
until the planner lands.

**Shared with Abo Dief (task D):** the static prefix is one prompt file used by both writers (e.g.
`prompts/p2_prefix/v001.md`); agree on it together. Its hard examples come from AMI teams in neither dev nor
test.

## Decisions
- Independent chunks + merge as the rival to the ledger — BooookScore: hierarchical merging beat incremental
  updating on every error type except inconsistency, and weaker models lost far more with incremental (a drop
  of 6.6 points for GPT-4, about 17 for GPT-3.5 and Mixtral), because each hierarchical call does one simple job.
- Expect split state — BooookScore read for meetings: a proposal in chunk 2 and "yeah, let's do that" in chunk 3
  become two items; a task cancelled in chunk 5 cannot delete the one written in chunk 2. The contradiction
  count measures this.
- The merge reads each item's cited utterances, not only the items — unlike BooookScore's merge, which saw only
  the summaries.
- Rendering: _to decide_ (see the overview; role + time give about 50% more chunks).

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
