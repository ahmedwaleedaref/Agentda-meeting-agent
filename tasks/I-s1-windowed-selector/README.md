# I — S1 selector, Design A (windowed cross-encoder)
Owner: Yehia Yosry

## Goal
S1 of pipeline P1: for every dialogue act of a meeting, decide whether it could be evidence for any item
(action item, decision, problem), tuned for recall so S2 and S3 never lose evidence they cannot recover.
Design A puts each utterance in the middle of its ±k neighbours and runs the whole window through one encoder.

## Status
- Done: labels (`agentda.selector_a.labels`), split `splits/ami_selector_a.json` (train 97 meetings / 25 teams,
  dev 20 / 5, test 20 / 5; identical to Design B's lists), base config `configs/base/selector_a.yaml`.
- Done: data pipeline (`dataset`, `sampler`, `collator`) and `scripts/stats_selector_a.py`. Train windows in
  tokens (mean / p99 / max): k=0 18 / 44 / 86, k=3 77 / 146 / 211, k=5 115 / 207 / 335 — none reaches 512.
- Done: model (1-output head, weighted BCE / focal), training loop, run folders, `scripts/train_selector_a.py`,
  `scripts/predict_selector_a.py`; CPU smoke run (1 train / 1 dev meeting, 1 epoch) trains, saves, reloads and scores.
- Done: evaluation (`selector_a.metrics`, `scripts/score_selector_a.py` -> `<run>/metrics/<split>.json` + a row in
  `results/selector_a.csv`); threshold, AP, budgets, distances and buckets checked identical to Design B's code.
- Done: Kaggle notebook `notebooks/kaggle_selector_a.ipynb` (2 runs at a time on T4 x2, then dev scoring).
- Done: exp01 (k = 3): dev AP 0.212 ± 0.004 (Design B exp05: 0.167), recall 0.90 at 34.8% selected (B: 35.8%);
  recall flat across distance buckets.
- Next: exp02 k = 0, exp03 k = 5, exp04 k = 10.
- Branch `I/s1-windowed-on-scaffold` = this work on top of task H's scaffold (`H/s1-selector`), using its
  `selector` uv extra (torch 2.16.0, transformers 5.27.1; DeBERTa forward + backward checked). exp01 above was run
  on `I/s1-windowed-selector` @ 04644ec with torch 2.14.1 / transformers 5.20.1.

## Decisions
- Gold = union of summlink evidence over action items, decisions and problems — what S1 is scored on.
- Split by team (AMI series), never by meeting — one team's meetings share people and task. Dev = official AMI
  dev scenario teams; train = every other scenario team; test = `splits/ami.json` test, run once per final setup.
- Own code under `selector_a/`, own split file and scripts — no dependency on other unmerged branches;
  splits and metric definitions match Design B so the two are comparable.
- Window `[CLS] left [SEP] [T] A: target [/T] [SEP] right`, speakers relabelled per window (target = A) — the
  design document's layout; AMI roles (PM, ...) are never input — they teach shortcuts.
- Too long for `max_tokens`: drop the farthest context utterance first, never the target — the old collator
  cut from the end, which could cut the target.
- Weighted BCE with `pos_weight` = negatives / positives in train (28.4: 2,761 of 81,080 acts are evidence).
- Extra metrics beyond Design B: recall on gold "suggest" acts (sug, el.sug) and on short turns (<= 3 words) —
  the replies and proposals the design document warns are easy to lose; dialogue-act labels are evaluation-only.
- Best epoch by dev average precision; threshold = highest one reaching recall 0.90 on dev; 3 seeds — same
  protocol as Design B.

## Experiments
| Exp | Question | Runs (train · score) | Result | Status |
|-----|----------|----------------------|--------|--------|
| [exp01](experiments/exp01_k3/NOTE.md) | k = 3: how well does Design A select evidence, and does it beat Design B? | 3 runs · metrics/dev.json | AP 0.212 ± 0.004 · R 0.90 at 34.8% selected · R@20% 0.706 · beats B (0.167) | done |
