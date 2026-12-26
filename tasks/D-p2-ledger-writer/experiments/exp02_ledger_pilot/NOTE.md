# exp02 — ledger_pilot

**Question:** compared with exp01, does showing the ledger remove duplicates across chunks, and does it lose or change
items on the way?
**Change:** nothing from `configs/base/p2_ledger_ami.yaml` except the name.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, all prompt pieces v001 · judge — (scored
later) · greedy · pilot · v1
**Runs:** predict `2026-12-25_0104_exp02_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

This run replays the saved answers of the Colab run `2026-12-24_2226_exp02_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` with the
code that records traces. The predictions are identical; the times below are from the Colab runs.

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

### Recall, precision and F1 per meeting
Counted by hand by one reader (Claude), not a score. The terms are explained in the [task README](../../README.md#results).

| | Item recall | Item precision | Item F1 | Evidence recall | Evidence precision | Evidence F1 |
|---|---|---|---|---|---|---|
| ES2011b | 7/12 (58%) | 7/19 (37%) | 45% | 8/12 (67%) | 8/15 (53%) | 59% |
| IS1008b | 1/8 (13%) | 1/16 (6%) | 8% | 2/2 (100%) | 2/2 (100%) | 100% |
| TS3004b | 3/8 (38%) | 3/19 (16%) | 22% | 5/16 (31%) | 5/17 (29%) | 30% |
| **All three** | 11/28 (39%) | 11/54 (20%) | 27% | 15/30 (50%) | 15/34 (44%) | 47% |

## Where the gold items were lost
17 of the 28 gold items were missed or found only in part. Each was traced through `pred_info`: what the ledger showed, what
the model proposed in that chunk, and what the checks did with it. "exp01" says whether the run without the ledger failed too.

| Gold item | Chunk | What happened there | Starts at | exp01 |
|---|---|---|---|---|
| ES2011b trouble with the laptops | 1 | our definition excludes it | definition | failed |
| ES2011b individual presentations | 4 | A2 says only "prepare new ideas" | writer: wording | failed |
| ES2011b no stand | 3 | "we probably leave that" read as "deferred" (D9) | writer: wording | failed |
| ES2011b the locator makes the stand unnecessary | 3 | same misreading; the reason is not written | writer: wording | failed |
| ES2011b scroll wheel | 3 | only a problem (P3); chunk 4 settles it, no operation follows | writer: type | **found** |
| IS1008b components concept | 4 | task read from the slide, nothing proposed | writer: nothing | failed |
| IS1008b user interface concept | 4 | same | writer: nothing | failed |
| IS1008b marketing concept | 4 | same | writer: nothing | failed |
| IS1008b choose the features next time | 4 | an action item (A5), gold has a decision | writer: type | failed |
| IS1008b slim, unbreakable, locator, speech | 2 | "slim" and "unbreakable" proposed, then rejected; the rest is spread over P2 and D5 | quote check | failed |
| IS1008b all features now, or fewer first? | 4 | P5 asks only "which features" | writer: wording | failed |
| IS1008b management's wishes unclear | 3 | only an action item (A3), with the wrong owner | writer: type | failed |
| TS3004b trendwatching | 5 | one-word task, nothing proposed | writer: nothing | failed |
| TS3004b simple buttons on top, others below | 5 | D3 (frequent buttons on top) is in the ledger; detail not added | ledger | **found** |
| TS3004b wrong target group, plans change | 4 | D2 is corrected; the problem is not written | writer: type | failed |
| TS3004b television only, plans change | 1 | the decision (D1) is written; the problem is not written | writer: type | failed |
| TS3004b recognise all brands | 3 | only the decision (D16), not the open question | writer: type | failed |

| Starts at | Gold items |
|---|---|
| Writer recorded the topic, but as another type | 6 |
| Writer proposed nothing | 4 |
| Writer recorded it with wrong or vague wording | 4 |
| Definition in the prompt | 1 |
| Ledger: a similar item was already there (probably) | 1 |
| Quote check | 1 |

- **14 of 17 start when the model reads the chunk**, not in the ledger's code or the checks.
- **15 of 17 fail without the ledger too.** exp01 found the other 2, so the ledger in the prompt may have caused them; one run
  cannot prove it. In return, exp02 found 2 gold items that exp01 did not.
- **The 6 with another type will score as misses**, because the evaluator matches items only within a type.

## Conclusion
On the pilot the ledger does its job: no topic is recorded twice, changed decisions are corrected instead of contradicted,
and the evidence of one item is collected across chunks, for 14% more prompt tokens and no more time. It does not find more
gold items, also not among those that cross a boundary. Three meetings are too few to say whether the two that got worse
are chance.

The quote check costs more than it saves: over both runs it rejected 5 operations, and all 5 quotes were real.

The ledger is not what holds the result back: most gold items are lost when the model reads the chunk. So the main changes
are to the shared prompt, not to the ledger. One change per experiment:
1. **Quote check** (code): accept "..." and stutters. Fixes the rejected items; can be tried on saved answers first.
2. **Types** (`items` v002): when a discussed question is settled, write both the problem and the decision; a changed or
   unclear requirement that forces the group to rethink is a problem. Aims at 5 of the 6 items with another type.
3. **Tasks** (`examples` v002): a task read from a slide or only named is an action item. Aims at 4 items.
4. **`update`** v002: add a new detail to the recorded item, keep it to one short sentence, leave out reasons. Aims at the
   ledger's own failure and the growing descriptions.

`items` and `examples` are shared with task E, so 2 and 3 need Yasser's agreement. Task E's note argues against tuning for the
tasks, because they come from AMI's script. The laptop trouble stays out: it is not useful in minutes.
