# exp01 — copy_pilot

**Question:** does the copy-by-ID probe work on real meetings (right prompts, right positions, sensible labels)?
**Change:** a probe, run with `scripts/probe.py`; it does not start from the base extraction config. `split: pilot`, 1 line per
position, every pilot meeting (sizes that do not fit are skipped).
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · prompt probe_copy v001 · no judge · pilot · v1
**Runs:** probe `2026-12-25_1309_exp01_copy_pilot_Qwen3.8-27B-UD-Q4_K_XL`

## Result
34 of 35 lines copied exactly; no answer cut off. All 35 answers were read by one reader (Claude): every label is right.

| Window | Exact | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| 4K | 15/15 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 8K | 14/15 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 |
| 16K | 5/5 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |

The one mistake (TS3004b, 8K, position 0.5): asked for `u341`, the model copied `u340`, the line just above, by the same speaker.

## Conclusion
The probe works: right prompts, right positions, sensible labels. There are too few questions to compare sizes or positions; the
`passed` values in `summary.json` mean nothing here. Next: exp02, with the prompt unchanged.
