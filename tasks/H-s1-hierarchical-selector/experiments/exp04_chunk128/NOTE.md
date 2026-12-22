# exp04 — chunk128

**Question:** does more reach help? 8% of train evidence utterances are more than 64 turns from their nearest
partner in the same item, 5% more than 128. Chunks of 128 put more partners in the same pass. Does it fit a T4?
**Change:** `train.chunk_size: 128`; `model.grad_checkpointing: true` (memory); `train.grad_accum_steps: 4` (4 × 128 = about 512
utterances per optimizer step, the same as exp05's 8 × 64); `hardware: Kaggle T4`. Compared with exp05 (chunk 64);
the step settings were changed from exp02's before any run, after exp02 trained unstably with 1 chunk per step.
**Setup:** DeBERTa-v3-base (fine-tuned) · 2 sequence layers · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** chunk 128 is adopted if dev recall in the ">30" distance bucket rises
and overall dev average precision does not drop by more than 1 seed standard deviation.
**Runs:** train `2026-12-22_0020_exp04_chunk128_seed42`, `2026-12-22_0036_exp04_chunk128_seed43`, `2026-12-22_0044_exp04_chunk128_seed44` · score `s01_dev` of each (Kaggle notebook `agentda-s1b-exp03-exp04`, version 1, commit d6e6f8f)

## Result
Dev, 20 meetings, 623 gold of 17,401 dialogue acts; `results/selector.csv`. Mean ± std over seeds 42, 43, 44.

| | exp05 (chunk 64) | exp04 (chunk 128) |
|---|---|---|
| Average precision | 0.167 ± 0.002 | **0.176 ± 0.004** (0.181 / 0.174 / 0.174) |
| Selected at τ (recall 0.90) | 35.8% | 35.3% ± 0.3% |
| Precision at τ | 0.090 | 0.091 |
| Recall at 10% / 20% / 30% budget | 0.445 / 0.657 / 0.823 | 0.449 / 0.660 / 0.835 |
| Pair recall | 0.672 | 0.656 ± 0.016 |

| Recall by distance | 1 | 2 | 3–5 | 6–10 | 11–30 | >30 | alone |
|---|---|---|---|---|---|---|---|
| exp05 | 0.852 | 0.896 | 0.882 | 0.926 | 0.958 | 0.949 | 0.959 |
| exp04 | 0.877 | 0.893 | 0.886 | 0.894 | 0.942 | 0.932 | 0.959 |

- The ">30" bucket falls on every seed (0.949 / 0.932 / 0.915 against exp05's 0.966 / 0.932 / 0.949). It holds 59
  gold utterances, so 0.017 is one utterance; the mean drop is about one utterance.
- Every exp04 seed beats every exp05 seed on AP. The gain is at distance 1 (0.852 → 0.877).
- Memory check: 3.7 GB peak with gradient checkpointing on the largest chunk (128 utterances). 345–352 s per epoch
  (exp05 261–271 s), about 24 minutes per run.

## Conclusion
By the rule chunk 128 is **not** adopted: recall in the ">30" bucket falls (0.949 → 0.932) instead of rising,
although AP does not drop (it rises by 0.009, 2–4 seed stds). The owner overrode the rule after the runs:
chunk 128 is adopted for its better AP, recall at small budgets and distance-1 recall. More reach did not help
far-apart evidence, as the rule expected; the likely gain is fewer training chunk edges (an utterance at a chunk's
start trains without its predecessor, half as often with 128). The base config now uses chunk 128, 4 chunks per
optimizer step and gradient checkpointing.
