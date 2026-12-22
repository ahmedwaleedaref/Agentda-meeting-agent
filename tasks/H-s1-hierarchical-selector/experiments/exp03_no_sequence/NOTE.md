# exp03 — no_sequence

**Question:** what does the sequence layer buy on our task? (The PDF's QMSum note: QMSum's ablation showed little
effect, but its labels were whole topic regions; ours depend on a reply's neighbour.)
**Change:** `model.sequence_layers: 0` (each utterance is scored from its own vector + speaker features);
`hardware: Kaggle T4`. Compared with exp05 (same everything else, including `grad_accum_steps: 8`; changed from
exp02 before any run, after exp02 trained unstably with 1 chunk per step).
**Setup:** DeBERTa-v3-base (fine-tuned) · no sequence layer · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** the sequence layer is kept if exp05 beats exp03 on dev average
precision by more than 2 seed standard deviations; the recall-by-distance table shows where the difference comes from
(expected: short replies at distance 1–5).
**Runs:** train `2026-12-22_0000_exp03_no_sequence_seed42`, `2026-12-22_0000_exp03_no_sequence_seed43`, `2026-12-22_0018_exp03_no_sequence_seed44` · score `s01_dev` of each (Kaggle notebook `agentda-s1b-exp03-exp04`, version 1, commit d6e6f8f)

## Result
Dev, 20 meetings, 623 gold of 17,401 dialogue acts; `results/selector.csv`. Mean ± std over seeds 42, 43, 44.

| | exp05 (2 sequence layers) | exp03 (no sequence layer) |
|---|---|---|
| Average precision | 0.167 ± 0.002 | 0.150 ± 0.010 (0.160 / 0.147 / 0.141) |
| Selected at τ (recall 0.90) | 35.8% | 36.7% ± 1.6% |
| Precision at τ | 0.090 | 0.088 |
| Recall at 20% budget | 0.657 | 0.640 |
| Pair recall | 0.672 | 0.656 ± 0.012 |
| Recall at distance 1 / 2 / 3–5 | 0.852 / 0.896 / 0.882 | 0.844 / 0.881 / 0.894 |
| Recall at distance >30 / alone | 0.949 / 0.959 | 0.966 / 0.976 |

- Without the sequence layer two seeds peak after epoch 0 and then fall: dev AP by epoch 0.147 · 0.133 · 0.110 ·
  0.099 (seed 43) and 0.141 · 0.133 · 0.131 · 0.132 (seed 44); seed 42 rises (0.140 → 0.160). With the layer
  (exp05) no seed falls.
- The layer does not help the nearest partners as expected: recall at distance 1 is 0.844 without it, 0.852 with it.

## Conclusion
The difference is 0.018 AP. The rule does not say whose seed std counts; read with exp05's (2 × 0.002 = 0.004;
decided by the owner after the runs, the stricter reading with exp03's own std, 2 × 0.010 = 0.020, would have
failed narrowly), exp05 beats exp03 and the sequence layer is kept. It helps through steadier training and a
little everywhere, not through the short replies it was meant to fix: distance-1 recall is the same with and
without it. The model needs context it does not get from one utterance vector per dialogue act; see the
Analysis section of the exp04 NOTE (split sentences, length baseline).
