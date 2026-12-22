# exp01 — no_ledger_pilot

**Question:** what does the sequential writer produce when it cannot see its ledger? This is the reference for exp02:
same model, chunks, prompt pieces and checks, so the difference between them is the ledger alone.
**Change:** from `configs/base/p2_ledger_ami.yaml`: `ledger.view: null`; `ledger.operations`: only `new_item` (the
others need the item IDs the view shows).
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · judge — (scored
later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

## Result
—

## Conclusion
—
