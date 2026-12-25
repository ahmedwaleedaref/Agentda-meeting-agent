# exp00 — zero_shot_pilot

**Question:** how far does the ledger writer get with instructions only, zero-shot? It is the starting point of this task's
experiments: exp02 is the same setup plus five worked examples, so the difference between them is what the examples add.
**Change:** from [exp02](../exp02_ledger_pilot/NOTE.md): `prompts/p2_prefix/examples/v001.md` removed from `ledger.prefix`. The
definitions of the three item types and the explanation of the operations stay, as in the standard zero-shot prompt.
**Expected (written before the run):** the examples show cases that are easy to get wrong: a requirement from outside, an idea
nobody takes up, a condition, a task without an answer. Without them we expect fewer valid items and no more gold items than
in exp02 (49 of 54 valid; 11 of 28 found). A difference of one or two items can be chance.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
judge — (scored later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

It was run after exp04; the number shows its place in the story, not the date.

## Result
—

## Conclusion
—
