# B — Standard zero-shot baseline
Owner: Ahmed Walled

## Goal
A baseline: one zero-shot LLM call over the whole meeting extracts action items, decisions and problems with
evidence, scored on the AMI test split.

## Status
- Done: base config, `scripts/predict.py` (run folders, `meta.json`, dirty-tree check, resume), LLM client +
  cache, standard pipeline, extraction prompt v001, Colab notebook (`notebooks/colab_predict.ipynb`).
- Done: pilot run (exp02) on 3 dev meetings, `2026-12-15_0914_exp02_pilot_dev3_Qwen3.8-27B-UD-Q4_K_XL` (not scored yet).
- Next: score exp02 once the evaluator + judge exist (task A), then exp01 on test. Task C (P2-B0) will need a standard
  run on dev with the same rendering as B0, as its reference.

## Decisions
- Whole meeting in one prompt — simplest baseline; longest test meeting ≈ 43.6k tokens with speaker role + start time, so serve with a 48k context.
- Short IDs `u1…uN` only inside prompts, mapped back to AMI IDs — shorter prompt; IDs outside `id_map` are dropped and counted.
- Each line shows start time and speaker role (`u12 [02:13] [B, Project Manager]: …`) — gives the model who/when;
  running without them is a later experiment (`speaker_info` / `show_time` in the config).
- Invalid model output: retry once, then an empty prediction recorded as a failure — one bad meeting must not stop a run.
- Model: Qwen3.8-27B as Unsloth's UD-Q4_K_XL GGUF (4-bit) on llama.cpp v1.1.1, Colab L4 — Colab gives us only
  an L4 (24 GB); the official FP8 model (31 GB) does not fit. All experiments stay on this setup so they compare.
- Thinking off (`enable_thinking: false`, as documented on the Qwen model card) — thinking on is a later experiment.
- Temperature 0 and an on-disk LLM cache — reruns are identical and free; interrupted runs resume.
- Experiment configs are full copies of the base config — no inheritance, easier to read.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp01](experiments/exp01_zero_shot_ami_test/NOTE.md) | Zero-shot standard pipeline on AMI test | — | — | planned |
| [exp02](experiments/exp02_pilot_dev3/NOTE.md) | Pilot: does the chain work on 3 dev meetings? | — | — | planned |
