# A — Schema, loaders and evaluator
Owner: Ahmed Walled (with Claude)

## Goal
Load AMI meetings and their gold items into one schema, and score predicted items against gold
(item P/R/F1 and evidence P/R/F1). See [AMI data model](../../concepts/ami-data-model.md) and
[matching and metrics](../../concepts/matching-and-metrics.md).

This task is also **T0, the shared foundation for P2** ([P2 overview](../../concepts/p2-overview.md)): every P2 task
must load, render, count tokens, chunk and score in exactly the same way, so that a difference between results
comes from the method, not the setup.

**T0 checklist:**
- [x] `render_transcript(meeting)`: utterances in order, text verbatim, `u{n} [B]: text`, long ↔ short ID map.
- [x] Speaker role and start time as optional switches (`speaker_info`, `show_time`), off in the function.
- [x] LLM client and on-disk cache (`llm/client.py`); Qwen3.8-27B Q4 GGUF on llama.cpp, Colab L4, 48K context.
- [x] Dev split: the official AMI dev scenario teams, split by team (`splits/ami.json`, `dev`, 20 meetings).
- [ ] **Evaluator and judge** (priority): item P/R/F1 per type; evidence F1 micro and macro; every number also
      split by where the evidence sits (five bins, 0–20% … 80–100% of the meeting); greedy matching for now.
      Judge model through the Gemini API.
- [ ] Token counter with the generator's tokenizer, per line and per prompt, so every prompt is known to fit.
- [ ] Chunk planner: core size as a parameter (4K / 8K / 16K), cuts only between utterances, overlap as a
      parameter (0 by default); core size and overlap as optional config fields.
- [ ] JSON-schema-constrained output through llama-server (check that our llama.cpp version supports it).
- [ ] Tests: rendering round-trips every utterance ID; token counts match the tokenizer; the chunk planner never
      cuts inside an utterance; the evaluator gives 1.0 when gold is scored against itself.

## Status
- Done: schema (`src/agentda/schema/`), AMI loaders + validation (`src/agentda/loaders/ami.py`),
  data copy script (`scripts/prepare_ami.py`), test, dev and pilot splits (`splits/ami.json`), loader tests.
- Done: run/scoring infrastructure — `scripts/score.py` writes `scores/sNN_…/` folders and `results/results.csv`.
- Next: the evaluator (`src/agentda/eval/`: `prf`, `evidence_f1`, `match_greedy`, `match_meeting`, `evaluate`)
  and the judge (`is_match`); judge prompt `prompts/judge/v001.md` is a placeholder. Then the token counter
  and the chunk planner, which tasks D and E need.
- Open: how the evidence-position bins handle a gold item with several evidence utterances, or none.

## Decisions
- Data copied to one folder per meeting (`data/AMI/<meeting_id>/`) — one loader argument per meeting; the source is by-type.
- Utterance and meeting IDs are the original AMI IDs — gold evidence uses them, so evidence compares as plain sets.
- Items read from `abstractive.json`, evidence from `summlink.json` — summlink silently omits unlinked items.
- Unlinked items kept with `evidence = []` — they are real gold items; only evidence scoring skips them.
- `*NA*` / `NA.` items dropped (count kept) — they mean "none of this type"; kept, they would be unmatchable gold.
- Unknown abstractive types raise an error — the evaluator only knows three types; silent skipping hides data issues.
- Test split = 20 meetings (ES2004, ES2014, IS1009, TS3003, TS3007, a–d) — EN2002 is in the official test set but has no gold items.
- Dev split = the official dev scenario teams (ES2003, ES2011, IS1008, TS3004, TS3006, a–d), split by team — QMSum: one
  team's four meetings share people and task, so a split by meeting leaks; the IB dev series has no summlink, so no gold.
- Judge called directly by the evaluator, no injectable/fake judge — simpler; matching is checked on real runs.
- Judge yes/no answers not recorded, only final pairs — a partial greedy answer list is misleading.
- Evidence reported micro and macro — they answer different questions (per evidence ID vs per item).
- Only `prf` and `evidence_f1` are unit-tested, with hand-computed numbers — the rest needs the LLM judge.
- Explicit loops, no comprehensions/lambdas — easier to read and debug for the team.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
