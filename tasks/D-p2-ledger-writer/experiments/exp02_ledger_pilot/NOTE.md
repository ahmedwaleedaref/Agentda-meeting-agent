# exp02 — ledger_pilot

**Question:** compared with exp01, does showing the ledger remove duplicates across chunks, and does it lose or change
items on the way?
**Change:** nothing from `configs/base/p2_ledger_ami.yaml` except the name.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · judge — (scored
later) · greedy · pilot · v1
**Runs:** predict `2026-12-24_2226_exp02_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

## Result
Counts from `meta.json`, next to exp01:

| | exp01, ledger hidden | exp02, ledger visible |
|---|---|---|
| Items | 67 | 54 |
| Operations (rejected) | 69 (2) | 68 (4) |
| Applied | 67 `new_item` | 54 `new_item`, 7 `update`, 3 `link` |
| Prompt / output tokens | 59,934 / 6,939 | 68,404 / 6,562 |
| Time in the model | 579 s | 562 s |

Read against the transcript by one reader (Claude), with the definitions of task E's exp01. This is not a score, and a
second reader has not checked it.

| | exp01 | exp02 |
|---|---|---|
| Topics recorded again by a later chunk (pairs) | 9 | 0 |
| … of which say the same thing | 2 | 0 |
| Items with evidence from more than one chunk | 0 | 6 |
| Gold items found (in part), of 28 | 11 (6) | 11 (7) |
| … of the 7 whose evidence crosses a chunk boundary | 4 (1) | 3 (2) |
| Valid items | 59 of 67 | 49 of 54 |

**What the ledger changed:** 5 of the 6 updates in TS3004b add or correct something. The clearest: D2 went from "forty and
older" to "younger than forty" when the new requirement arrived, where exp01 keeps both. "No speech recognition" and "one
level of buttons", said again at the end, became evidence of the first item.

**Gold items that differ:**
- Better: ES2011b unclear requirements (missed → found; in exp01 the quote check rejected it) and the locator's beep
  (in part → found, without the invented "incoming calls").
- Worse: ES2011b scroll wheel (a decision in exp01, here only the question "whether to replace the number buttons") and
  TS3004b simple buttons on top, complicated ones below (found → in part).

**Not valid:** ES2011b D9 ("deferred", but the group drops the stand), IS1008b A3 (wrong owner: it is the Project Manager's
task), TS3004b D8 (an idea left open). Borderline: IS1008b D5 (one person's preference), TS3004b D13 ("why not?").

**Rejected operations:**
- 3 by the quote check, all in IS1008b. The words are all in the transcript, but the model joined two parts with "...". Two
  valid items were lost: unbreakable, and universal and slim. The third repeats "unbreakable" as a task.
- 1 link from an action item to a problem, which the rules do not allow. Correct.

**Not used:** `mention` and `cancel`. The model used `update` for recaps too. Updated descriptions grow: TS3004b D5 went from
13 words to 33, because each update added reasons.

## Conclusion
On the pilot the ledger does its job: no topic is recorded twice, changed decisions are corrected instead of contradicted,
and the evidence of one item is collected across chunks, for 14% more prompt tokens and no more time. It does not find more
gold items, also not among those that cross a boundary. Three meetings are too few to say whether the two that got worse
are chance.

The quote check costs more than it saves: over both runs it rejected 5 operations, and all 5 quotes were real.

Next, one change at a time: (1) let the quote check accept "..." and stutters; (2) `update` prompt v002: keep the
description short and leave out reasons; (3) both writers on dev, once the evaluator or the shared chunk planner lands.
