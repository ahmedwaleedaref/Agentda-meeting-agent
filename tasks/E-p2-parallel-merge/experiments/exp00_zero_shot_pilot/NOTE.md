# exp00 — zero_shot_pilot

**Question:** what does the model get right and wrong with instructions only (zero-shot), when every chunk is written on its own?
This is the starting point we should have had before exp01: without it we cannot tell what the model does by itself from what
the examples or the merge add.
**Change:** from [exp01](../exp01_entailment_merge_pilot/NOTE.md):
- `ledger.prefix`: `prompts/p2_prefix/examples/v001.md` removed, as in task D's exp00. The item definitions stay; they contain
  short sample sentences, as the standard zero-shot prompt does.
- `ledger.tolerant_quotes: true`, task D's check from their [exp03](../../../D-p2-ledger-writer/experiments/exp03_tolerant_quotes_pilot/NOTE.md).
  The exact check rejected two real items in exp01. No chunk sees what another chunk wrote, so the check cannot change what
  the model writes, only what is kept. Items that only the tolerant check accepts are marked `tolerated_quote` in `events`.
- `ledger.merge_model: null`. The merge does not change what the model writes either.

So the examples are the only difference in what the model reads. To compare with exp01 and task D's exp00, which used the
exact check, leave the marked items out and take exp01 before its merge.

**Expected (written before the run):** about the same gold items as with examples (exp01: 11 of 28), and problems worded as "The
group discusses …" instead of short questions. That is what task D saw when it removed the examples. A difference of one or
two items can be chance.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
tolerant quotes · merge off · judge — (scored later) · greedy · pilot · v1
**Runs:** predict — · score — (no run yet)

It is set up after exp01; the number shows its place in the story, not the date, as in task D.

## What it is compared with
Same meetings, model and chunk size. Going across changes only the examples, going down only the ledger. The three finished runs
used the exact quote check and were read by hand by one reader; these are not scores.

| | With 5 examples | Zero-shot |
|---|---|---|
| **No ledger** | exp01 before the merge (= D exp01): 11 gold items found, 6 in part; 59 of 67 valid | **this run** |
| **Ledger** | D exp02: 11 found, 7 in part; 49 of 54 valid | D exp00: 12 found, 4 in part; 48 of 54 valid |

Task D's results are in its [README](../../../D-p2-ledger-writer/README.md#results).

## How we find what to improve
1. **Gold items not found:** follow each one through `pred_info` to the first step that went wrong, with task D's categories:
   nothing written · another type · wrong or vague wording · rejected by the quote check · excluded by our definition.
2. **Our items that are not valid** by our definitions: idea left open · wrong owner · invented detail · misread · out of date ·
   repeats another item. An item without gold is not wrong for that reason.
3. **Compare the four runs.** A mistake in all four is the model's own, and is what to improve. A mistake in only one of them
   can be chance.
4. **Turn a mistake into a change only if our item definitions ask for it.** Mistakes that come from AMI's script (tasks read
   from the scenario's slides) are counted, not fixed.

The pilot shows which kinds of mistake there are. Three meetings are too few to choose between prompts; that is for dev, with
the evaluator.

## Result
—

## Conclusion
—
