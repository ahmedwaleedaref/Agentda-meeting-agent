# exp02 — pilot_dev3

**Question:** does the whole chain work on real meetings (Colab llama-server → predict → predictions on Drive), and what
do the outputs look like (valid JSON? sensible items? evidence IDs valid? time and memory per meeting)?
Uses 3 dev meetings, not test, so looking at the outputs does not tune anything on the test set.
**Change:** `dataset.split: pilot` (ES2011b, IS1008b, TS3004b); `llm.base_url` → llama-server in Colab; `llm.model`: Unsloth UD-Q4_K_XL
GGUF of Qwen3.8-27B (4-bit; the FP8 model does not fit the L4, the only GPU Colab gives us);
`llm.extra_body`: thinking off; `llm.hardware`.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · extraction prompt v001 · judge — (scored later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

## Result
—

## Conclusion
—
