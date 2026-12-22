# exp01 — k3

**Question:** Design A at k = 3 (the old repo's best window): how well does it select gold evidence on dev, and
does it beat Design B (exp05: AP 0.167 ± 0.002, recall 0.90 at 35.8% selected)?
**Change:** `hardware`: "Kaggle T4".
**Setup:** microsoft/deberta-v3-base · k = 3 · weighted BCE (pos_weight 28.4 from train) · 3 epochs · threshold at
recall 0.90 on dev · seeds 42, 43, 44 · dev (20 meetings, 17,401 utterances, 623 gold) · v1 · commit 04644ec
**Runs:** train `2026-12-22_0529_exp01_k3_seed42`, `2026-12-22_0529_exp01_k3_seed43`, `2026-12-22_0604_exp01_k3_seed44`
· score `metrics/dev.json` of each run (rows in `results/selector_a.csv`)

## Result
Mean ± std over 3 seeds (Design B exp05 from `results/selector.csv` on its branch, same split and metric code):

| Metric (dev) | Design A exp01 | Design B exp05 |
|---|---|---|
| Average precision | **0.212 ± 0.004** | 0.167 ± 0.002 |
| Selected at recall 0.90 | **34.8% ± 0.6** | 35.8% |
| Precision at recall 0.90 | 0.093 | 0.090 |
| Random floor (same selection size) | 0.367 | 0.372 |
| Recall at top 10 / 20 / 30 % | **0.463 / 0.706 / 0.851** | 0.445 / 0.657 / 0.823 |
| Pair recall | 0.688 ± 0.036 | 0.672 |

- Best epoch: 2, 3, 2 (dev AP per epoch ~0.176 → ~0.211 → ~0.208): 3 epochs are enough. ~11.4 min per epoch on one T4.
- Recall by distance to the nearest other evidence of the same item (gold count): 1: 0.887 (160) · 2: 0.885 (90) ·
  3-5: 0.889 (138) · 6-10: 0.907 (72) · 11-30: 0.910 (63) · >30: 0.898 (59) · alone: 1.000 (41).
- Recall by position decile: 0.77 in the first tenth of a meeting, 0.87–0.94 elsewhere.
- Extras: recall on gold "suggest" acts 0.939 (176 gold); on short turns 0.458 (only 8 gold: too few to read).

## Conclusion
Design A ranks evidence clearly better than Design B (AP +0.045, about 27% higher, seed spread ~0.004), and keeps
more evidence at every fixed budget; at the recall-0.90 operating point the gain is small (34.8% vs 35.8%
selected): the last 10% of evidence is hard for both. Recall is flat across distance buckets, so at this threshold
the ±3 reach limit does not show (design document build order, step 3: "flat → A is enough"). Next: k = 0 (what
context adds), k = 5 and k = 10 (does more reach still raise AP); the first tenth of each meeting is the weakest region.
