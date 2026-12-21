# exp01 — frozen

**Question:** does the whole chain work on Kaggle (train → best.pt + dev predictions → score), and what does a cheap
Design B give: a frozen DeBERTa-v3-base computes each utterance's vector once, and only the speaker embeddings,
the 2-layer sequence Transformer and the head are trained, over the whole meeting in one pass (no chunks)?
**Change:** `model.freeze_encoder: true`; `train.chunk_size: 0` (whole meeting); `train.epochs: 10` (only the small
layers train, so an epoch is cheap); `hardware: Kaggle T4`.
**Setup:** DeBERTa-v3-base (frozen, mean pool) · 2 sequence layers · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** the chain works if all 3 seeds finish and dev recall at the threshold
is ≥ 0.90 by construction; the design is worth fine-tuning (exp02) if dev average precision is clearly above the
evidence rate (0.036, the AP of random scores) and recall at the 20% budget is above the random floor (0.20).
**Runs:** train `2026-12-21_2142_exp01_frozen_seed42`, `2026-12-21_2142_exp01_frozen_seed43`, `2026-12-21_2144_exp01_frozen_seed44` · score `s01_dev` of each (Kaggle notebook `agentda-s1b-exp01-frozen`, version 1, commit 6b005b9)

## Result
Dev, 20 meetings, 17,401 dialogue acts, 623 gold (3.6%); mean ± std over seeds 42, 43, 44 (`results/selector.csv`).

| Metric | exp01 | Floor |
|---|---|---|
| Average precision | 0.141 ± 0.003 | 0.036 (evidence rate) |
| Recall at τ (target 0.90) | 0.900 | — |
| Selected at τ | 42.0% ± 1.6% | — |
| Precision at τ | 0.077 ± 0.003 | — |
| Random selector recall, same budget | 0.430 ± 0.014 | — |
| Recall at 10% / 20% / 30% budget | 0.387 / 0.597 / 0.751 | 0.10 / 0.20 / 0.30 |
| Pair recall (all members of a group kept) | 0.724 ± 0.048 | — |

- Recall by distance is flat (seed 42: 0.88 at 1 turn, 0.92 at 6–10, 0.93 above 30 turns, 0.95 alone): long
  distances are not lost, but nearby context does not visibly help either.
- Recall by position: the first decile of a meeting is the weak spot (0.69 / 0.58 / 0.40 by seed against 0.80–1.00
  elsewhere): evidence in the opening minutes is missed most.
- Dev AP is 0.11–0.14 after the first epoch and moves only within 0.125–0.143 afterwards; best epochs 5, 2, 3.
- Memory check: 1.2 GB peak on the longest meeting (TS3005d, 2,280 utterances in one pass). The whole notebook
  ran in 8.5 minutes; each run in under 2 minutes.

## Conclusion
The chain works on Kaggle: all 3 seeds finished, best.pt and dev predictions were written and scored, and recall at
τ is 0.90. Both parts of the rule hold: AP 0.141 is about 4× the evidence rate, and recall at the 20% budget, 0.597,
is about 3× the random floor (0.20). Design B is worth fine-tuning (exp02). But a frozen encoder is a weak filter:
reaching recall 0.90 needs 42% of the meeting, and AP stops improving after one epoch, so the frozen vectors are the
limit, not training time.
