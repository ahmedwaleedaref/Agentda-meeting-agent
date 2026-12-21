# exp04 — chunk128

**Question:** does more reach help? 8% of train evidence utterances are more than 64 turns from their nearest
partner in the same item, 5% more than 128. Chunks of 128 put more partners in the same pass. Does it fit a T4?
**Change:** `train.chunk_size: 128`; `model.grad_checkpointing: true` (memory); `hardware: Kaggle T4`.
Compared with exp02 (chunk 64).
**Setup:** DeBERTa-v3-base (fine-tuned) · 2 sequence layers · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** chunk 128 is adopted if dev recall in the ">30" distance bucket rises
and overall dev average precision does not drop by more than 1 seed standard deviation.
**Runs:** train — · score — (no run yet)

## Result
—

## Conclusion
—
