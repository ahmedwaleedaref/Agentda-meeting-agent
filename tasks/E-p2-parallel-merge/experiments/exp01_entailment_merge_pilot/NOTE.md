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

Everything below was read by hand against the transcript, by one reader (Claude); it is not a score. AMI's gold is incomplete, so the
number of items is not a target. Two questions count: are the gold items found, and are our items valid by our definitions?
The failures are sorted with the design's categories (§13.6), as in [exp00](../exp00_zero_shot_pilot/NOTE.md).

**Gold items found:** 11 of 28, and 6 more in part or as another type. The merge changes none of these.

| Missed | Count | Gold items |
|---|---|---|
| Never written (W1) | 6 | IS1008b: three concept presentations, read from the slide (u588, u589, u591) · TS3004b: trendwatching (u1223) · TS3004b: wrong target group; recognising all brands, each written only as a decision (D23, D19) |
| Excluded by our definition | 2 | ES2011b: trouble with the laptops · TS3004b: television only, which the group accepts at once (u89–u94): a decision, and written as one (D1) |
| Written but wrong | 2 | ES2011b: no stand, and the reason (u311–u319). D9 says "deferred", but the group drops it |
| Rejected by the quote check | 1 | ES2011b: unclear requirements (u599) |

| In part | Why |
|---|---|
| IS1008b: choose the features next time | wrong type (W5): A5 is an action item, gold has a decision |
| IS1008b: management's wishes unclear | wrong type (W5) and wrong person (W6): A3 |
| IS1008b: slim, simple, locator, speech, hard material | split (W4): D4 and D6 have two of the features |
| IS1008b: all features now, or fewer first? | P5 asks only which features |
| ES2011b: individual presentations | A2 says only "prepare new ideas" |
| ES2011b: the locator beeps, without a light | D10 adds "incoming calls", which nobody says |

**Valid items:** 58 of the 67 written. A decision can be agreed, unchallenged (stated firmly, nobody objects), announced or
reported, as in the design.

| Not valid | Items |
|---|---|
| Not supported by the transcript (W2) | ES2011b D9: the stand is dropped, not deferred · ES2011b D10: "incoming calls" · TS3004b D8: favourites, left open · TS3004b D14: mute button, left open · TS3004b D17: red light, disputed right after |
| Wrong person (W6) | IS1008b A3: the Project Manager, not the Marketing Expert |
| Contradiction left in the output | TS3004b D2 and D5, for people over forty, while D23 says younger than forty |
| Borderline, not counted as valid | TS3004b D16: different colours, "maybe" at first and accepted in passing later |

The first reading counted 59: it took the red light (D17) as valid.

**Quote check:** both rejected items were real. The model had left a stutter out of its quote ("o onl use only").

**What counts as a duplicate:** two items that say the same thing. If one says something the other does not, they are separate.

**Merged pairs** (C1, all in TS3004b), 1 right and 2 wrong:
- D1 + D22, right: both say the remote is for television only.
- D1 + D12, wrong: D12 says there is no second level of buttons and gives "only for television" as the reason. The model
  matched the reason and missed the decision.
- D9 + D10, wrong: "no play and pause buttons" and "no previous-channel button". Without the "not" the model keeps them
  apart, but it does not join every pair of negated sentences.

**Duplicate missed:** ES2011b D13/D14: one scroll wheel, written once as a mouse pad and once as an iPod wheel.

**Related, but not duplicates** (each says something the other does not): ES2011b P1/P2; TS3004b D3/D28, D4/D24, D4/D25,
D12/D29. The 9 one-way pairs are not duplicates either, for the same reason.

## Conclusion
Most of what the writer records is valid, also where AMI has no gold for it. It leaves out some
tasks and the problems behind some decisions, and the quote check loses real items. The four missed tasks were given by AMI's
scenario. They count as misses by our definition, but a rule made only for them would fit the prompt to AMI.

Independent chunks repeated themselves less than expected: 2 duplicates in 67 items, of which the merge found 1. It also
joined 2 pairs that should stay apart, so on the pilot it did more harm than good and should not run on dev unchanged. The
dev check did not show this: gold descriptions are short, make one statement each and are rarely negated.

Next: [exp00](../exp00_zero_shot_pilot/NOTE.md), the same setup without the worked examples. For the quote check, task D's
`tolerant_quotes` accepts both rejected quotes; [exp02](../exp02_tolerant_quotes_pilot/NOTE.md) tests it on the zero-shot setup.
