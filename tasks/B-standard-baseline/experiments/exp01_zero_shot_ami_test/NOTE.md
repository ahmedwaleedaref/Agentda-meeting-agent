# exp01 — zero_shot_ami_test

**Question:** how well does one zero-shot LLM call over the whole meeting extract action items, decisions and
problems (with evidence) on the AMI test split?
**Change:** `llm.base_url` → llama-server in Colab; `llm.model`: Unsloth UD-Q4_K_XL
GGUF of Qwen3.8-27B (4-bit; the FP8 model does not fit the L4, the only GPU Colab gives us);
`llm.extra_body`: thinking off; `llm.hardware`.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · extraction prompt v001 · judge `<judge-model-id>` + prompt v001 · greedy · test · v1
**Runs:** predict — · score — (no run yet)

## Result
—

## Conclusion
—
