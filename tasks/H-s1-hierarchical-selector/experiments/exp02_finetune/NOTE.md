# exp02 — finetune

**Question:** how much does fine-tuning the encoder add over exp01, with chunks of 64 utterances (the base config)?
**Change:** none from the base config except `hardware: Kaggle T4` (encoder fine-tuned, chunk 64, 4 epochs).
**Setup:** DeBERTa-v3-base (fine-tuned, lr 1e-5, mean pool) · 2 sequence layers (lr 1e-4) · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** fine-tuning is adopted if mean dev average precision beats exp01 by
more than 2 standard deviations of the seeds; otherwise exp01's frozen setting stays the default (cheaper).
**Runs:** train — · score — (no run yet)

## Result
—

## Conclusion
—
