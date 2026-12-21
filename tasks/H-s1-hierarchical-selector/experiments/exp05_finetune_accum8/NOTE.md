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
**Runs:** train — · score — (no run yet)

## Result
—

## Conclusion
—
