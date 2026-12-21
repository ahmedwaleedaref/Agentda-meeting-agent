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
**Runs:** train — · score — (no run yet)

## Result
—

## Conclusion
—
