# exp01 — entailment_merge_pilot

**Question:** when every chunk is written on its own, how many duplicates does the merge by entailment remove, how many does
it miss (look at the one-way pairs in `entailed_pairs` first), and does it ever join two different items?
**Change:** from task D's [exp01](../../../D-p2-ledger-writer/experiments/exp01_no_ledger_pilot/NOTE.md), which is this
writer without the merge: `ledger.merge_model: microsoft/deberta-large-mnli`.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · merge:
microsoft/deberta-large-mnli on the CPU · judge — (scored later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

## Result
—

## Conclusion
—
