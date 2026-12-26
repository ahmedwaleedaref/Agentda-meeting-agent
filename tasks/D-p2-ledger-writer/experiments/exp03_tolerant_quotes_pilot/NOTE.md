# exp03 — tolerant_quotes_pilot

**Question:** the exact quote check rejected 3 real quotes in exp02. Does the tolerant check bring those items back, and what
does the model do differently once they are in the ledger?
**Change:** from [exp02](../exp02_ledger_pilot/NOTE.md): `ledger.tolerant_quotes: true`.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · judge — (scored
later) · greedy · pilot · v1
**Runs:** predict `2026-12-24_2347_exp03_tolerant_quotes_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

11 of the 13 calls have the same prompt as in exp02 and reuse its saved answers. Only IS1008b chunks 3 and 4 are new, because
the ledger they see is different.

## Result
Counts from `meta.json`, next to exp02:

| | exp02, exact quotes | exp03, tolerant quotes |
|---|---|---|
| Items | 54 | 55 |
| Operations (rejected) | 68 (4) | 66 (1) |
| Rejected by the quote check | 3 | 0 |
| Accepted only by the tolerant check | — | 3 |

ES2011b and TS3004b are identical to exp02. In IS1008b (16 → 17 items):

| Chunk | Change | Items |
|---|---|---|
| 2 | **+3**, accepted by the tolerant check | unbreakable (D4); universal and slim (D6); a task that repeats "unbreakable" (A1) |
| 4 | **−2**, no longer proposed by the model | complaints about too many, small and unclear buttons; a sleek and simple design with few buttons |

The other items of chunks 3 and 4 are the same, three of them with slightly different wording.

Read by one reader (Claude), not a score: gold items found are unchanged, 11 of 28 and 7 in part. The gold item "slim shape,
simple interface, hard material, …" gains "slim" and "unbreakable" and loses "simple", so it is still found in part. Valid items:
50 of 55 (exp02: 49 of 54).

The remaining rejection is again a link from an action item to a problem, which the rules do not allow.

### Recall, precision and F1 per meeting
Counted by hand by one reader (Claude), not a score. The terms are explained in the [task README](../../README.md#results).

| | Item recall | Item precision | Item F1 | Evidence recall | Evidence precision | Evidence F1 |
|---|---|---|---|---|---|---|
| ES2011b | 7/12 (58%) | 7/19 (37%) | 45% | 8/12 (67%) | 8/15 (53%) | 59% |
| IS1008b | 1/8 (13%) | 1/17 (6%) | 8% | 2/2 (100%) | 2/2 (100%) | 100% |
| TS3004b | 3/8 (38%) | 3/19 (16%) | 22% | 5/16 (31%) | 5/17 (29%) | 30% |
| **All three** | 11/28 (39%) | 11/55 (20%) | 27% | 15/30 (50%) | 15/34 (44%) | 47% |

## Conclusion
The tolerant check does its job: every real quote is accepted. Keep it on in the next experiments.

It does not raise the number of gold items found. The two items that disappeared show a side effect: a change in the ledger
changes what the model writes later. Nothing in the ledger replaces them, so they are losses, not avoided repeats. One case
in one meeting cannot say whether a fuller ledger makes the model leave things out; look at this again on dev.

Next: the item types, the largest cause of lost gold items in [exp02](../exp02_ledger_pilot/NOTE.md).
