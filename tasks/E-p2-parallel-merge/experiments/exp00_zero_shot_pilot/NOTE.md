# exp00 — zero_shot_pilot

**Question:** how far does the parallel writer with its merge get with instructions only, zero-shot? It is the counterpart of
task D's [exp00](../../../D-p2-ledger-writer/experiments/exp00_zero_shot_ledger_pilot/NOTE.md), which is zero-shot with the
ledger, and the starting point for finding what to improve.
**Change:** from [exp01](../exp01_entailment_merge_pilot/NOTE.md): `prompts/p2_prefix/examples/v001.md` removed from
`ledger.prefix`, as in task D's exp00. The item definitions stay; they contain short sample sentences, as the standard
zero-shot prompt does. The merge and the exact quote check are the same as in exp01.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
exact quotes · merge: microsoft/deberta-large-mnli on the CPU · judge — (scored later) · greedy · pilot · v1
**Runs:** predict `2026-12-26_1110_exp00_zero_shot_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

It is set up after exp01; the number shows its place in the story, not the date, as in task D.

## What it is compared with
Same meetings, model and chunk size. Going across changes the examples, going down how repeats are handled: by our merge or by
the ledger. All four use the exact quote check and were read by hand by one reader (Claude); these are not scores.

| | With 5 examples | Zero-shot |
|---|---|---|
| **Merge (task E)** | exp01: 11 gold items found, 6 in part; 58 of 67 valid | **exp00, this run: 11 found, 6 in part; 61 of 67 valid** |
| **Ledger (task D)** | D exp02: 11 found, 7 in part; 49 of 54 valid | D exp00: 12 found, 4 in part; 48 of 54 valid |

Task D's results are in its [README](../../../D-p2-ledger-writer/README.md#results).

## How the failures are counted
With the categories agreed for the project: the design's error taxonomy (§13.6) and the failure categories in the
[task README](../../README.md#goal).

| Design category | Code | Error | Task E category |
|---|---|---|---|
| Never written | W1 | Gold item missed | |
| | W1p | Missed, and its evidence is mid-meeting or near a chunk boundary | exchange split across chunks |
| Written but wrong | W2 | Invented item: not in the gold and not supported by the transcript | |
| | W3 / W4 | Two gold items in one / one gold item in two | |
| | W5 | Wrong type | |
| | W6 | Wrong field, on AMI the owner | |
| | C1 | Merge error: a repeat left, or two items joined | duplicate the merge missed · two different items wrongly merged |
| | — | | contradiction left in the output |

Gold items are counted after the writer and again after the merge (§13.7). "Right item, wrong evidence" and the link errors
need the stages that are not built yet. Items the quote check rejects have no category in the design, so they are listed apart.

## Result
Counts from `meta.json`: 13 chunks, 13 calls, 68 operations, 1 rejected (quote not found), 67 items, 1 merged, 0 failures;
54,552 prompt and 6,938 output tokens. The 4 calls of ES2011b were answered from the cache.

| Type | Written | After the merge | Gold |
|------|---------|-----------------|------|
| Decisions | 46 | 45 | 14 |
| Problems | 11 | 11 | 7 |
| Action items | 10 | 10 | 7 |
| All | 67 | 66 | 28 |

Everything below was read by hand against the transcript, by one reader (Claude); it is not a score.

### Gold items
11 of 28 found, 6 in part or as another type, 11 missed. The merge changes none of these.

| | Found | In part | Missed |
|---|---|---|---|
| Decisions, 14 | 9 | 3 | 2 |
| Problems, 7 | 0 | 2 | 5 |
| Action items, 7 | 2 | 1 | 4 |

| Missed | Count | Gold items |
|---|---|---|
| Never written (W1) | 6 | IS1008b: three concept presentations, read from the slide (u588, u589, u591) · TS3004b: trendwatching (u1223) · TS3004b: wrong target group; recognising all brands, each written only as a decision (D21, D18) |
| Excluded by our definition | 2 | ES2011b: trouble with the laptops · TS3004b: television only, which the group accepts at once (u89–u94): a decision, and written as one (D1) |
| Written but wrong | 2 | ES2011b: no stand, and the reason (u311–u319). D10 says "deferred", but the group drops it |
| Rejected by the quote check | 1 | ES2011b: unclear requirements (u599), a real item; the model left a stutter out of its quote |

The four missed tasks were given to the participants by AMI's scenario. They are still action items by our definition, so they
count as misses. Two of the never written items have evidence in two chunks: wrong target group and recognising all brands.

| In part | Why |
|---|---|
| IS1008b: choose the features next time | wrong type (W5): A5 is an action item, gold has a decision |
| IS1008b: management's wishes unclear | wrong type (W5) and wrong person (W6): A3 |
| IS1008b: slim, simple, locator, speech, hard material | split (W4): D4 and D6 have two of the features |
| IS1008b: all features now, or fewer first? | P4 asks only which features |
| ES2011b: individual presentations | A2 says only "prepare new ideas" |
| TS3004b: complicated features hidden | D2 has only the frequent buttons on top |

### Our items
61 of 67 valid by our definitions. An item without gold is not wrong for that reason.

| Not valid | Items |
|---|---|
| Not supported by the transcript (W2) | ES2011b D10: the stand is dropped, not deferred · TS3004b D9: favourites button, left open ("So maybe not") · TS3004b D16: red light, disputed right after ("it doesn't have to be red") |
| Wrong person (W6) | IS1008b A3: the Project Manager, not the Marketing Expert · IS1008b A6: help for the Industrial Designer, not the User Interface Designer |
| Borderline, not counted as valid | TS3004b D15: different colours ("why not?") |

### The merge
One merge, and it is wrong (C1): TS3004b D12, "not a two-level remote, as it is only for television", went into D1, "TV only".
exp01 joined the same two. No duplicate was missed. No contradiction is left in the output.

7 topics come up again in a later chunk, but none says the same thing twice: IS1008b A2/A6; TS3004b D4/D22, D4/P2, D6/D14,
D6/D15, D12/D26, D19/D23.

### Against task D's exp00
The verdicts are the same for 26 of the 28 gold items, and the same 11 are missed by both.

| | exp00, merge | D exp00, ledger |
|---|---|---|
| Gold items found (in part), of 28 | 11 (6) | 12 (4) |
| … decisions, of 14 / problems, of 7 / action items, of 7 | 9 / 0 / 2 | 9 / 1 / 2 |
| Items written | 67 | 54 |
| Valid items | 61 of 67 (91%) | 47 of 54 (87%) |
| Topics recorded again by a later chunk | 7 | 1 |
| Evidence recall on the items found, counted as in task D | 12/30 (40%) | 13/39 (33%) |
| Rejected by the quote check | 1 | 4 |
| Prompt tokens | 54,552 | 63,052 |

- Task D's note counts 48 valid items. The red light (their TS3004b D12) is not counted here, for the same reason as our D16.
- The two gold items that differ are problems of IS1008b: "all features now, or fewer first?" (found there, in part here) and
  "management's wishes unclear" (missed there, in part here).

## Conclusion
Without the examples the writer does as well as with them: the same number of gold items, and the same 11 missed as in exp01.
Task D's ledger misses these 11 too. So the examples, the ledger and the merge do not decide what is found. The quote check
rejects one of the 11 and our definition excludes two; the other 8 are lost when the model reads the chunk.

Problems are the weakest type: none of the 7 is found in full. In two cases the model writes the decision, but not the
problem behind it: wrong target group and recognising all brands.

The ledger repeats fewer topics. The merge had no duplicate to join in this run, and its one merge was wrong.

The pilot has three meetings, so a difference of one gold item can be chance.
