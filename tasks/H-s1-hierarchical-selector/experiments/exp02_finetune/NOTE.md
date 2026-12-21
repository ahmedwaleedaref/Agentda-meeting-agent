# exp02 — finetune

**Question:** how much does fine-tuning the encoder add over exp01, with chunks of 64 utterances (the base config)?
**Change:** none from the base config except `hardware: Kaggle T4` (encoder fine-tuned, chunk 64, 4 epochs).
**Setup:** DeBERTa-v3-base (fine-tuned, lr 1e-5, mean pool) · 2 sequence layers (lr 1e-4) · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** fine-tuning is adopted if mean dev average precision beats exp01 by
more than 2 standard deviations of the seeds; otherwise exp01's frozen setting stays the default (cheaper).
**Runs:** train `2026-12-21_2159_exp02_finetune_seed42`, `2026-12-21_2159_exp02_finetune_seed43`, `2026-12-21_2219_exp02_finetune_seed44` · score `s01_dev` of each (Kaggle notebook `agentda-s1b-exp02-finetune`, version 1, commit 6b005b9)

## Result
Dev, 20 meetings, 623 gold of 17,401 dialogue acts; `results/selector.csv`.

| Seed | AP | Best epoch | Dev AP by epoch | Selected at τ | R@20% | Pair recall |
|---|---|---|---|---|---|---|
| 42 | 0.176 | 3 | 0.166 · 0.176 · 0.163 · 0.176 | 43.1% | 0.645 | 0.819 |
| 43 | 0.090 | 3 | 0.048 · 0.042 · 0.086 · 0.090 | 47.3% | 0.477 | 0.622 |
| 44 | 0.168 | 0 | 0.168 · 0.134 · 0.149 · 0.157 | 37.9% | 0.628 | 0.638 |
| **mean ± std** | **0.145 ± 0.048** | | | 42.8% ± 4.7% | 0.583 ± 0.093 | 0.693 ± 0.109 |
| exp01 (frozen) | 0.141 ± 0.003 | | | 42.0% ± 1.6% | 0.597 ± 0.004 | 0.724 ± 0.048 |

- Training is unstable. Weighted BCE at chance (p = 0.5, pos_weight 28, 3.4% positives) is about 1.32; every seed
  starts there (1.3–1.9 at step 50) and rises to 2–3 during warmup, i.e. worse than chance. Seed 43 stays at 2–3
  for all 4 epochs and its dev AP after epoch 0 (0.048) is near the random 0.036; seed 42 falls to about 0.75 by
  epoch 3.
- Thresholds are tiny (0.003–0.04, exp01 0.24–0.42): the fine-tuned models push nearly every score towards 0.
- The first decile of the meeting is no longer the weak spot: recall there 0.67 / 0.87 / 0.87 (exp01 0.69 / 0.58 / 0.40).
- 7.2 GB peak memory on the largest chunk (64 utterances); 287–308 s per epoch, about 20 minutes per run.

## Conclusion
By the rule, fine-tuning is not adopted: mean AP beats exp01 by 0.003, far less than 2 × 0.048, so exp01's frozen
setting stays the default. The rule does not settle whether fine-tuning helps: two seeds (0.176, 0.168) beat
every exp01 seed and one (0.090) is far below, and the loss curves show unstable optimisation rather than a
ceiling. The likely cause is the step size: one optimizer step is one chunk of 64 utterances, about 2 of them
positive and each weighted 28 times, so a step is driven by one or two examples. exp01 used the same learning rates
and weight but stepped on whole meetings (about 800 utterances) and was stable. Next: exp05 accumulates 8 chunks per
step (about 512 utterances) with everything else unchanged.
