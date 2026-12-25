# exp02 — copy_dev

**Question:** at which window sizes (4K, 8K, 16K) can the model copy a line when given its ID, and does it depend on where the
line sits?
**Change:** against exp01: `split: dev`, 4 lines per position, only meetings of at least 16,000 tokens, so that every size uses
the same meetings.
**Size:** 403 questions from 7 meetings (counted with `--dry-run`): 23 to 28 per window size and position.
**Pass rule, set before the run:** a size passes with at least 95% exact copies overall and at least 90% at every position. A size
that fails is not used by any task.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · prompt probe_copy v001 · no judge · dev · v1
**Runs:** probe — (no run yet)

## Result
—

## Conclusion
—
