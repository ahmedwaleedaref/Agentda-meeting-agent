# C — P2-B0 baseline (T1)
Owner: Talaat

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** how well does the simplest P2 do end to end, and at which stage does it lose items and evidence?
Every later P2 task reports its gain against this number.

**Build** (a new pipeline, e.g. `p2_b0`):
- [ ] **Writer:** one JSON call on the whole transcript (every AMI meeting fits in 48K when rendered plain),
      returning items with type and description. No ledger, no operations, no evidence.
- [ ] **Retrieval:** top-10 utterances per item by its description, BM25 first (dense optional). No LLM.
- [ ] **Selection:** one LLM call per item picks its evidence IDs, only from that item's menu.
- [ ] **Output:** unsupported items kept and flagged; short IDs mapped back to AMI IDs
      (`common.map_ids_back`); the result validated as a `MeetingAnn`, so `score.py` can score it.

**Measure** (dev split):
- items: P / R / F1 per type; evidence: P / R; both by evidence position (five bins, from T0's evaluator);
- recall at each stage boundary: gold items written at all → gold evidence in the menu → gold evidence picked
  (this is T5's input, so keep every menu in `pred_info`);
- calls, tokens and time per meeting.

**Reference:** B0 finds evidence by retrieval + selection; task B's standard pipeline writes it inline in the
same call. The difference between them is the first P2 finding. For a fair comparison, run the standard
pipeline on dev with **the same rendering** as B0 (a new experiment in task B).

**Failure categories to start from** (rename after reading): item never written · item written with a wrong
field · evidence not in the menu · evidence in the menu but not picked · duplicate item · invented item.

**Done when:** the table above for dev, 20 failures read and counted per category, and one paragraph on which
stage loses most.

## Status
Not started. Available now: rendering, short-ID mapping, the cached LLM client, `predict.py`, the dev and
pilot splits. Waiting on T0: the evaluator and judge (needed for any item or evidence score).

**First step, needs no LLM and no judge:** BM25 retrieval with the **gold** descriptions as queries. For every
gold item in dev, retrieve the top K utterances and measure the share of its gold evidence that is in the top
K (recall@5, 10, 20), per type and by position. This is the best retrieval can do with perfect descriptions,
and the same code becomes B0's retrieval step. Add a BM25 package with `uv add <pkg>`.

**Then:** the writer prompt (`prompts/p2_b0_writer/v001.md`) and the selection prompt, tried on `pilot`.

## Decisions
- Simplest version first — Building Effective Agents: start as simple as possible and add complexity only when
  a measurement shows it helps.
- Rendering: _to decide_ (see the overview: role + time make TS3006d too long for one 48K call).

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
