# C — P2-B0 baseline (T1)
Owner: Talaat

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** how well does the simplest P2 do end to end, and at which stage does it lose items and evidence?
Every later P2 task reports its gain against this number.

**Build** (a new pipeline, e.g. `p2_b0`):
- [x] **Writer:** one JSON call on the whole transcript (every AMI meeting fits in 48K when rendered plain),
      returning items with type and description. No ledger, no operations, no evidence.
- [x] **Retrieval:** top-10 utterances per item by its description, BM25 first (dense optional). No LLM.
- [x] **Selection:** one LLM call per item picks its evidence IDs, only from that item's menu.
- [x] **Output:** unsupported items kept and flagged; short IDs mapped back to AMI IDs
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
**All four steps are built and tested without the model** (`src/agentda/retrieval.py`, `src/agentda/pipelines/p2_b0.py`).
exp01: with perfect descriptions, BM25 puts only 21.9% of the evidence in a menu of 10. Next: exp02 on Colab.
```bash
uv run python scripts/retrieval_recall.py --config tasks/C-p2-b0-baseline/experiments/exp01_bm25_gold_queries/config.yaml
```
Available now: rendering, short-ID mapping, the cached LLM client, `predict.py`, the dev and
pilot splits. Waiting on T0: the evaluator and judge (needed for any item or evidence score).

**First step, needs no LLM and no judge:** BM25 retrieval with the **gold** descriptions as queries. For every
gold item in dev, retrieve the top K utterances and measure the share of its gold evidence that is in the top
K (recall@5, 10, 20), per type and by position. This is the best retrieval can do with perfect descriptions,
and the same code becomes B0's retrieval step. Add a BM25 package with `uv add <pkg>`.

**Then:** the writer prompt (`prompts/p2_b0_writer/v001.md`) and the selection prompt, tried on `pilot`.

## Decisions
- Simplest version first — Building Effective Agents: start as simple as possible and add complexity only when
  a measurement shows it helps.
- BM25 package: `bm25s` — maintained (release of November 2026) and needs only numpy; `rank-bm25` was last released in 2022.
- Lines that share no word with the description stay out of the menu — they all score 0, so their order would mean nothing.
- `L_C_D_` is searched as `lcd` — AMI spells abbreviations with underscores, the descriptions do not.
- Rendering: role, no time — 33 of the 41 gold action items on dev name a role; the longest dev meeting is then 35.4K tokens
  and fits in 48K, with the time it is 47.8K and does not. Tasks D and E use plain lines plus a speaker list: agree on one
  rendering before the final comparison.
- Writer prompt = task B's v001 without the evidence and time parts — then B0 and the standard pipeline differ in how they find
  evidence, not in how the items are defined.
- The menu is shown in meeting order — the model should judge the lines, not trust the first one.
- Why an item has no evidence is kept in `pred_info` (`items[].status`), not in the prediction — the shared schema stays as is.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp01](experiments/exp01_bm25_gold_queries/NOTE.md) | With the gold descriptions as queries, how much gold evidence does BM25 find (dev)? | `2026-12-25_2039_exp01_bm25_gold_queries_bm25` · — | 21.9% of the evidence lines in a menu of 10 (best possible 88.0%) | done |
| [exp02](experiments/exp02_b0_pilot/NOTE.md) | Does P2-B0 work end to end (pilot)? | — | — | planned |
