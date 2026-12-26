# exp00 — zero_shot_pilot

**Question:** how far does the parallel writer with its merge get with instructions only, zero-shot? It is the counterpart of
task D's [exp00](../../../D-p2-ledger-writer/experiments/exp00_zero_shot_ledger_pilot/NOTE.md), which is zero-shot with the
ledger, and the starting point for finding what to improve.
**Change:** from [exp01](../exp01_entailment_merge_pilot/NOTE.md): `prompts/p2_prefix/examples/v001.md` removed from
`ledger.prefix`, as in task D's exp00. The item definitions stay; they contain short sample sentences, as the standard
zero-shot prompt does. The merge and the exact quote check are the same as in exp01.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
exact quotes · merge: microsoft/deberta-large-mnli on the CPU · judge — (scored later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

It is set up after exp01; the number shows its place in the story, not the date, as in task D.

## What it is compared with
Same meetings, model and chunk size. Going across changes the examples, going down how repeats are handled: by our merge or by
the ledger. All four use the exact quote check. The three finished runs were read by hand by one reader (Claude); these are not scores.

| | With 5 examples | Zero-shot |
|---|---|---|
| **Merge (task E)** | exp01: 11 gold items found, 6 in part; 59 of 67 written items valid; 64 left after the merge | **this run** |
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
—

## Conclusion
—
