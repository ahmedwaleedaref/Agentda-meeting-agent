# exp04 — chunk128

**Question:** does more reach help? 8% of train evidence utterances are more than 64 turns from their nearest
partner in the same item, 5% more than 128. Chunks of 128 put more partners in the same pass. Does it fit a T4?
**Change:** `train.chunk_size: 128`; `model.grad_checkpointing: true` (memory); `train.grad_accum_steps: 4` (4 × 128 = about 512
utterances per optimizer step, the same as exp05's 8 × 64); `hardware: Kaggle T4`. Compared with exp05 (chunk 64);
the step settings were changed from exp02's before any run, after exp02 trained unstably with 1 chunk per step.
**Setup:** DeBERTa-v3-base (fine-tuned) · 2 sequence layers · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** chunk 128 is adopted if dev recall in the ">30" distance bucket rises
and overall dev average precision does not drop by more than 1 seed standard deviation.
**Runs:** train — · score — (no run yet)

## Result
—

## Conclusion
—
