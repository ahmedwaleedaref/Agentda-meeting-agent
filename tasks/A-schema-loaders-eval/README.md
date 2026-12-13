# A — Schema, loaders and evaluator
Owner: <owner>

## Goal
Load AMI meetings and their gold items into one schema, and score predicted items against gold
(item P/R/F1 and evidence P/R/F1). See [AMI data model](../../concepts/ami-data-model.md) and
[matching and metrics](../../concepts/matching-and-metrics.md).

## Status
- Done: schema (`src/agentda/schema/`), AMI loaders + validation (`src/agentda/loaders/ami.py`),
  data copy script (`scripts/prepare_ami.py`), test split (`splits/ami.json`), loader tests.
- Done: run/scoring infrastructure — `scripts/score.py` writes `scores/sNN_…/` folders and `results/results.csv`.
- Not done: evaluator (`src/agentda/eval/`: `prf`, `evidence_f1`, `match_greedy`, `match_meeting`, `evaluate`)
  and the judge (`is_match`); judge prompt `prompts/judge/v001.md` is a placeholder.

## Decisions
- Data copied to one folder per meeting (`data/AMI/<meeting_id>/`) — one loader argument per meeting; the source is by-type.
- Utterance and meeting IDs are the original AMI IDs — gold evidence uses them, so evidence compares as plain sets.
- Items read from `abstractive.json`, evidence from `summlink.json` — summlink silently omits unlinked items.
- Unlinked items kept with `evidence = []` — they are real gold items; only evidence scoring skips them.
- `*NA*` / `NA.` items dropped (count kept) — they mean "none of this type"; kept, they would be unmatchable gold.
- Unknown abstractive types raise an error — the evaluator only knows three types; silent skipping hides data issues.
- Test split = 20 meetings (ES2004, ES2014, IS1009, TS3003, TS3007, a–d) — EN2002 is in the official test set but has no gold items.
- Judge called directly by the evaluator, no injectable/fake judge — simpler; matching is checked on real runs.
- Judge yes/no answers not recorded, only final pairs — a partial greedy answer list is misleading.
- Evidence reported micro and macro — they answer different questions (per evidence ID vs per item).
- Only `prf` and `evidence_f1` are unit-tested, with hand-computed numbers — the rest needs the LLM judge.
- Explicit loops, no comprehensions/lambdas — easier to read and debug for the team.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
