# exp01 — entailment_merge_pilot

**Question:** when every chunk is written on its own, how many duplicates does the merge by entailment remove, how many does
it miss (look at the one-way pairs in `entailed_pairs` first), and does it ever join two different items?
**Change:** from task D's [exp01](../../../D-p2-ledger-writer/experiments/exp01_no_ledger_pilot/NOTE.md), which is this
writer without the merge: `ledger.merge_model: microsoft/deberta-large-mnli`.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · merge:
microsoft/deberta-large-mnli on the CPU · judge — (scored later) · greedy · pilot · v1
**Runs:** predict `2026-12-22_2253_exp01_entailment_merge_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

## Result
Counts from `meta.json`: 13 chunks, 69 operations, 2 rejected (quote not found), 67 items, 3 merged, 0 failures.

| Type | Written | After the merge | Gold |
|------|---------|-----------------|------|
| Decisions | 49 | 46 | 14 |
| Problems | 10 | 10 | 7 |
| Action items | 8 | 8 | 7 |
| All | 67 | 64 | 28 |

Everything below was read by hand against the transcript; it is not a score.

**What counts as a duplicate:** two items that say the same thing. If one says something the other does not, they are separate.

**Merged pairs** (all in TS3004b), 1 right and 2 wrong:
- D1 + D22, right: both say the remote is for television only.
- D1 + D12, wrong: D12 says there is no second level of buttons and gives "only for television" as the reason. The model
  matched the reason and missed the decision.
- D9 + D10, wrong: "no play and pause buttons" and "no previous-channel button". Without the "not" the model keeps them
  apart, but it does not join every pair of negated sentences.

| Failure category | Count | Cases |
|------------------|-------|-------|
| Two different items merged | 2 | TS3004b D1/D12, D9/D10 |
| Duplicate the merge missed | 1 | ES2011b D13/D14: one scroll wheel, written once as a mouse pad and once as an iPod wheel |
| Contradiction left in the output | 1 | TS3004b D2 "forty and older" / D23 "younger than forty": the team corrected itself |
| Task never written | 3 | IS1008b u588, u589, u591: the individual tasks for the next meeting |
| Invented detail | 1 | ES2011b D10: "incoming calls"; the talk is about the locator beep |

**Related, but not duplicates** (each says something the other does not): ES2011b P1/P2; TS3004b D3/D28, D4/D24, D4/D25,
D12/D29. The 9 one-way pairs are not duplicates either, for the same reason.

## Conclusion
Independent chunks repeated themselves less than expected: 2 duplicates in 67 items, of which the merge found 1. It also
joined 2 pairs that should stay apart, so on the pilot it did more harm than good and should not run on dev unchanged. The
dev check did not show this: gold descriptions are short, make one statement each and are rarely negated.

Duplicates are not the main problem. Without any, 65 items would remain against 28 gold ones: the writer records too many
decisions and misses clear tasks. AMI's gold is brief and often puts several decisions in one item, so part of the difference
is not an error. Next: improve the writer, together with task D, which uses the same prompts.
