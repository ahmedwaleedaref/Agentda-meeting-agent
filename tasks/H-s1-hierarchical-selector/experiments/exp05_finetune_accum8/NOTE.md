# exp05 — finetune_accum8

**Question:** is exp02's instability the step size? exp02 steps on one chunk of 64 utterances (about 2 positives,
each weighted 28 times); its loss rose above chance during warmup and one seed (43) never learned.
**Change from exp02:** `train.grad_accum_steps: 8` (8 chunks, about 512 utterances and 17 positives, per optimizer
step; close to exp01's whole-meeting steps); `train.log_every: 10` (optimizer steps). Everything else as exp02.
Side effect: 8× fewer optimizer steps (about 690 over 4 epochs instead of 5,500) at the same learning rates.
**Setup:** DeBERTa-v3-base (fine-tuned, lr 1e-5, mean pool) · 2 sequence layers (lr 1e-4) · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** training counts as stable if every seed's dev AP after epoch 0 is
above exp01's mean (0.141) and the seed std of final dev AP is below 0.02. Fine-tuning is adopted as the default
if exp05's mean dev AP beats exp01 (0.141 ± 0.003) by more than 2 standard deviations of exp05's seeds; if stable but
not better, exp01's frozen setting stays the default. exp03 and exp04 take `grad_accum_steps` from whichever wins.
**Runs:** train `2026-12-21_2255_exp05_finetune_accum8_seed42`, `2026-12-21_2255_exp05_finetune_accum8_seed43`, `2026-12-21_2315_exp05_finetune_accum8_seed44` · score `s01_dev` of each (Kaggle notebook `agentda-s1b-exp05-finetune-accum8`, version 1, commit 85e9825)

## Result
Dev, 20 meetings, 623 gold of 17,401 dialogue acts; `results/selector.csv`.

| | exp01 (frozen) | exp02 (1 chunk / step) | **exp05 (8 chunks / step)** |
|---|---|---|---|
| Average precision | 0.141 ± 0.003 | 0.145 ± 0.048 | **0.167 ± 0.002** |
| Selected at τ (recall 0.90) | 42.0% ± 1.6% | 42.8% ± 4.7% | **35.8% ± 0.4%** |
| Precision at τ | 0.077 | 0.076 | **0.090 ± 0.001** |
| Random selector recall, same budget | 0.430 | 0.444 | 0.373 ± 0.006 |
| Recall at 10% / 20% / 30% budget | 0.387 / 0.597 / 0.751 | 0.385 / 0.583 / 0.745 | **0.445 / 0.657 / 0.823** |
| Pair recall | 0.724 ± 0.048 | 0.693 ± 0.109 | 0.672 ± 0.012 |

| Seed | AP | Dev AP by epoch | Best epoch |
|---|---|---|---|
| 42 | 0.169 | 0.152 · 0.155 · 0.169 · 0.165 | 2 |
| 43 | 0.167 | 0.159 · 0.163 · 0.163 · 0.167 | 3 |
| 44 | 0.165 | 0.142 · 0.164 · 0.165 · 0.163 | 2 |

- Training is stable: the loss starts at 1.15–1.45 and peaks at 1.24–1.45 (exp02: rose to 2–4), ending at 0.6–0.8.
- Recall by distance now falls towards the nearest partners (seed 42: 0.85 at 1 turn, 0.89 at 2, 0.88 at 3–5,
  0.93 at 6–10, 0.95 at 11–30, 0.97 above 30; seeds 43 and 44 alike, 0.84–0.87 at 1 turn); exp01 was flat. Pair
  recall drops with it (0.67 against 0.72). Short replies next to their partner are the evidence missed most.
- First decile of the meeting: recall 0.82 / 0.87 / 0.87 (exp01 0.69 / 0.58 / 0.40).
- 261–271 s per epoch, about 20 minutes per run; the notebook ran 44 minutes.

## Conclusion
Stable by the rule: every seed's dev AP after epoch 0 (0.152, 0.159, 0.142) is above exp01's 0.141 (seed 44 only
just), and the seed std of final AP is 0.002 (< 0.02). Fine-tuning is adopted: mean AP 0.167 beats exp01's 0.141
by 0.026, against 2 × 0.002. At recall 0.90, S2 now receives 35.8% of the meeting instead of 42%. exp02's
instability was the step size, and 8 chunks per step is the default for fine-tuned runs; exp03 and exp04 use it
(exp04 with 4 chunks of 128, the same utterances per step). Open: the nearest partners are now the hardest
(0.84–0.87 at distance 1), which is what the sequence layer is meant to fix; exp03 measures what it adds.
