# exp02 — pilot_dev3

**Question:** does the whole chain work on real meetings (Colab vLLM → predict → predictions on Drive), and what
do the outputs look like (valid JSON? sensible items? evidence IDs valid? time and memory per meeting)?
Uses 3 dev meetings, not test, so looking at the outputs does not tune anything on the test set.
**Change:** `dataset.split: pilot` (ES2011b, IS1008b, TS3004b); `llm.base_url` → vLLM in Colab;
`llm.model: Qwen/Qwen3.8-27B-FP8`; `llm.extra_body`: thinking off; `llm.hardware`.
**Setup:** Qwen/Qwen3.8-27B-FP8 · extraction prompt v001 · judge — (scored later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

## Result
—

## Conclusion
—
