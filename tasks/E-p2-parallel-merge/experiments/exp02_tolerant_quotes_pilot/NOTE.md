# exp02 — tolerant_quotes_pilot

**Question:** the exact quote check rejected one real item in [exp00](../exp00_zero_shot_pilot/NOTE.md). Does the tolerant check
bring it back, and does anything else change?
**Change:** from exp00: `ledger.tolerant_quotes: true`.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
tolerant quotes · merge: microsoft/deberta-large-mnli on the CPU · judge — (scored later) · greedy · pilot · v1
**Runs:** predict `2026-12-26_1238_exp02_tolerant_quotes_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

The prompts are the same as in exp00, so all 13 calls reuse its saved answers and the model's 68 operations are identical. Only
the quote check and the merge ran again.

## Result
Counts from `meta.json`, next to exp00:

| | exp00, exact quotes | exp02, tolerant quotes |
|---|---|---|
| Operations (rejected) | 68 (1) | 68 (0) |
| Accepted only by the tolerant check | — | 1 |
| Items written | 67 | 68 |
| … decisions / problems / action items | 46 / 11 / 10 | 46 / 12 / 10 |
| Items after the merge | 66 | 67 |

**The item that came back** is ES2011b P5, "Whether the remote must be compatible with DVD players or only television." (u599,
u602). The model had repaired a stutter in its quote: the transcript has "if they meant o onl use only for television". It is the
gold item "The new requirements from the management regarding use with multiple devices were unclear", which cites the same two
utterances.

Every other item is the same as in exp00, and so is the merge: one, the wrong one (TS3004b D12 into D1). P5 was not merged. Only
one ID moved: ES2011b P5 of exp00, the function switch, is P6 here.

### Gold items
Read by hand by one reader (Claude); it is not a score. Only P5 was read again; the other verdicts are those of exp00.

| | exp00 | exp02 |
|---|---|---|
| Gold items found (in part), of 28 | 11 (6) | 12 (6) |
| … decisions, of 14 / problems, of 7 / action items, of 7 | 9 / 0 / 2 | 9 / 1 / 2 |
| Missed | 11 | 10 |
| Valid items | 61 of 67 | 62 of 68 |
| Evidence recall on the items found, counted as in task D | 12/30 (40%) | 14/32 (44%) |

P5 is counted as found, although it names the open question and not that the requirements came from management. Task D counts the
same gold item as found in its exp02 to exp04.

| Missed | Count | Gold items |
|---|---|---|
| Never written (W1) | 6 | IS1008b: three concept presentations · TS3004b: trendwatching · TS3004b: wrong target group; recognising all brands, each written only as a decision (D21, D18) |
| Excluded by our definition | 2 | ES2011b: trouble with the laptops · TS3004b: television only |
| Written but wrong | 2 | ES2011b: no stand, and the reason |

**Television only** is excluded because the group accepts the requirement at once (u89–u94). By our definition that is a decision,
and the model wrote it correctly (D1). exp00 first counted it as never written; its note is corrected.

### The problem behind a decision
Two problems of TS3004b are missing next to a decision that is valid. Both were lost when the model read the chunk: all 28
operations of this meeting passed the quote check.

| Gold problem | What the transcript shows | What the model wrote |
|---|---|---|
| Wrong target group, plans change | "Oh , this is a problem" (u951), "It changes things" (u958), "That kinda changes the whole situation" (u968) | D21, customers younger than forty, from u953 and u955 |
| Recognising all brands | how the remote can work with every television, discussed from u653 to u698 | D18, the automatic search, from u698 ("so we use that") |

- The gold text of the second says that the group did not reach a decision. The transcript shows one: "so we use that" (u698) and
  "that's the right uh option" (u731).
- The model can write both types for one topic. In three cases it did so inside one chunk: favourites (TS3004b P1/D9), speech
  recognition (ES2011b P2/D7) and VCR (ES2011b P3/D12).
- Why it leaves the problem out in these two is not known: thinking is off, so there is no reasoning to read.

## Conclusion
The tolerant check brings back the one real item that the exact check rejected, and changes nothing else. In task D's
[exp03](../../../D-p2-ledger-writer/experiments/exp03_tolerant_quotes_pilot/NOTE.md) the recovered items changed the ledger, and two
other items were no longer proposed. Here every chunk is written on its own, so the other answers stay the same.

The run does not show whether the check would let an invented quote through, because no quote in it was invented. One gold item on
three meetings is a small difference.

Of the 10 gold items still missed, our definition excludes 2 and the other 8 are lost when the model reads the chunk.
