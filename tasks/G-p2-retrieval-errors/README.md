# G — Retrieval and selection error analysis (T5)
Owner: not assigned (starts after task C has cached output)

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** when gold evidence is missed, was it never retrieved (not in the menu) or retrieved but not picked?
For which item types and roles?

**Build:**
- [ ] On T1's (task C) cached output, for every gold evidence utterance of a matched item: was it in the menu?
      Was it picked?
- [ ] Recall@K at K = 5, 10, 20, split by item type and by role (proposal / response, task / owner,
      statement / acceptance).
- [ ] Then one switch at a time: BM25 + dense; utterances within ±5 of the writer's anchors; the next turns by
      other speakers; a search hint written by the writer for each item (keeps Stage 2 LLM-free); a
      cross-encoder rerank (query and utterance read together).

**Decision rule:** most misses not in the menu → improve retrieval. Most in the menu but not picked → improve the
selection prompt. A selector-to-retrieval loop is considered only after both are measured.

**Done when:** the miss split per type and role, recall@K per switch, 20 misses read, and one paragraph on which
side to fix first.

## Status
Parked. Starts when task C has run on dev and kept its menus in `pred_info`.

## Decisions
- Retrieval tuned for recall first — the selector can only pick from its menu; a miss there cannot be recovered.
- Similarity alone is not enough — QMSum: a similarity-based locator scored below random (55.97 vs 58.86
  ROUGE-L recall); replies like "Fine by me" share no words with what they accept.
- Measure before adding a feedback loop — Building Effective Agents: a loop pays off only when it fixes a
  measured failure.
- Retrieval variants are cheap to rerun — Stage 2 has no LLM and Stage 1 output is cached.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
