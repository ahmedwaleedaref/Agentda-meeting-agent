# exp01 — no_ledger_pilot

**Question:** what does the sequential writer produce when it cannot see its ledger? This is the reference for exp02:
same model, chunks, prompt pieces and checks, so the difference between them is the ledger alone.
**Change:** from `configs/base/p2_ledger_ami.yaml`: `ledger.view: null`; `ledger.operations`: only `new_item` (the
others need the item IDs the view shows).
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · judge — (scored
later) · greedy · pilot · v1
**Runs:** predict `2026-12-25_0104_exp01_no_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

This run replays the saved answers of the Colab run `2026-12-24_2216_exp01_no_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` with the
code that records traces. The predictions are identical; the time below is from the Colab run.

## Result
Counts from `meta.json`: 13 chunks, 13 calls, 69 operations, 2 rejected (quote not found), 67 items, 0 failures; 59,934
prompt and 6,939 output tokens; 579 s in the model.

The counts are the same as in task E's exp01, which is this writer plus a merge step, and the items its note describes
are the same ones, so the setup reproduces. Its reading of the 67 items is used here: 11 of 28 gold items found and 6 in
part; 59 of 67 items valid.

**Repeated topics:** in 9 pairs, a later chunk records again what an earlier chunk had already recorded. Two of them say
the same thing (ES2011b D13/D14; TS3004b D1/D22). In the others the later item adds or changes something: ES2011b P1/P2;
TS3004b D2/D23, D3/D28, D4/D24, D4/D25, D12/D29, D20/D26. D2 and D23 contradict each other: forty and older, then younger
than forty.

**Rejected operations:** both quotes were real; the model left a stutter out ("o onl use only", "under the n under").

These are counts from reading, not scores.

### Recall, precision and F1 per meeting
Counted by hand by one reader (Claude), not a score. The terms are explained in the [task README](../../README.md#results).

| | Item recall | Item precision | Item F1 | Evidence recall | Evidence precision | Evidence F1 |
|---|---|---|---|---|---|---|
| ES2011b | 6/12 (50%) | 6/20 (30%) | 38% | 5/10 (50%) | 5/12 (42%) | 45% |
| IS1008b | 1/8 (13%) | 1/17 (6%) | 8% | 2/2 (100%) | 2/3 (67%) | 80% |
| TS3004b | 4/8 (50%) | 4/30 (13%) | 21% | 3/16 (19%) | 3/9 (33%) | 24% |
| **All three** | 11/28 (39%) | 11/67 (16%) | 23% | 10/28 (36%) | 10/24 (42%) | 38% |

## Conclusion
Without the ledger the writer finds most of what matters, but repeats topics in long meetings and keeps decisions that the
group later changed. TS3004b, the longest meeting, has 7 of the 9 pairs. exp02 shows what the ledger does about it.
