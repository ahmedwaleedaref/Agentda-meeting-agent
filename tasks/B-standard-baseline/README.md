# B — Standard zero-shot baseline
Owner: <owner>

## Goal
A baseline: one zero-shot LLM call over the whole meeting extracts action items, decisions and problems with
evidence, scored on the AMI test split.

## Status
- Done: base config (`configs/base/standard_ami.yaml`), `scripts/predict.py` (run folders, `meta.json`,
  dirty-tree check, resume).
- Not done: LLM client + cache (`src/agentda/llm/client.py`), pipeline (`src/agentda/pipelines/`),
  extraction prompt (`prompts/standard/v001.md` is a placeholder). No run yet.

## Decisions
- Whole meeting in one prompt — simplest baseline; longest test meeting ≈ 42.4k tokens with speaker role + start time, so serve with a 48k context.
- Short IDs `u1…uN` only inside prompts, mapped back to AMI IDs — shorter prompt; IDs outside `id_map` are dropped and counted.
- Speaker shown as the AMI letter (`[B]`), not the role — roles are a separate, later experiment.
- Invalid model output: retry once, then an empty prediction recorded as a failure — one bad meeting must not stop a run.
- Temperature 0 and an on-disk LLM cache — reruns are identical and free; interrupted runs resume.
- Experiment configs are full copies of the base config — no inheritance, easier to read.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp01](experiments/exp01_zero_shot_ami_test/NOTE.md) | Zero-shot standard pipeline on AMI test | — | — | planned |
