# exp04 — items_v002_pilot

**Question:** in exp02 and exp03, 6 of the 17 lost gold items were recorded only as another type. Does `items` v002, which says
when a topic gives both a problem and a decision, bring them back without adding problems that are not there?
**Change:** from [exp03](../exp03_tolerant_quotes_pilot/NOTE.md): `prompts/p2_prefix/items/v002.md` instead of `v001.md`.
**Expected (written before the run):** aims at 5 gold items: ES2011b scroll wheel; IS1008b management's wishes unclear; TS3004b
wrong target group, television only, recognise all brands. It works if at least 3 of them are found with the right type, the
11 gold items found before stay, and the share of valid items does not drop (exp03: 50 of 55).
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, items v002, all other prompt pieces v001 ·
judge — (scored later) · greedy · pilot · v1
**Runs:** predict `2026-12-25_0006_exp04_items_v002_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

## Result
Counts from `meta.json`, next to exp03:

| | exp03, items v001 | exp04, items v002 |
|---|---|---|
| Items | 55 | 59 |
| … decisions / problems / action items | 36 / 10 / 9 | 38 / 11 / 10 |
| Operations (rejected) | 66 (1) | 66 (1) |
| Applied | 55 `new_item`, 7 `update`, 3 `link` | 59 `new_item`, 3 `update`, 3 `link` |

Read against the transcript by one reader (Claude), as in exp02. This is not a score.

| | exp03 | exp04 |
|---|---|---|
| Gold items found (in part), of 28 | 11 (7) | 12 (8) |
| … decisions, of 14 / problems, of 7 / action items, of 7 | 8 / 1 / 2 | 8 / 1 / 3 |
| Topics recorded again by a later chunk (pairs) | 0 | 3 |
| Valid items | 50 of 55 | 51 of 59 |

**Against the expectations:**
1. At least 3 of the 5 targeted gold items: **no, 1**, and 1 more in part.

| Targeted gold item | Chunk | What the model wrote | Found |
|---|---|---|---|
| ES2011b scroll wheel | 3, 4 | the question (P3), then the decision (D13) with a link | yes |
| TS3004b wrong target group, plans change | 4 | the decision (D16) and a problem (P2), but as "how to appeal to a younger audience" | in part |
| TS3004b television only, plans change | 1 | only the decision (D1), as before | no |
| TS3004b recognise all brands | 3 | only the decision (D13), as before | no |
| IS1008b management's wishes unclear | 3 | only the action item with the wrong owner (A4), as before | no |

2. The 11 gold items found before stay: **almost, 10.** The locator's beep is now found in part: D10 gives the beep to the sender
   instead of the remote. The other new gold item, TS3004b trendwatching, was not a target.
3. The share of valid items does not drop: **no**, 91% → 86%.

**Repeated topics**, all in TS3004b, where exp03 used `update`:
- P1 and P2: chunk 1 records the target group as a problem. Chunk 4 updates P1 to "under forty" and also adds P2, which says the
  same.
- D8 and D19: no two-level design; a single level of buttons.
- D14 and D17: the buttons light up; they light up for twenty seconds.

**Not valid:** ES2011b D9 (as in exp02), D10 (the wrong part beeps); IS1008b A1 (repeats D4), A4 (wrong owner), P4 (an idea of one
person that nobody takes up); TS3004b P1 (repeats P2), D7 (an idea left open), D10 ("why not?").

### Recall, precision and F1 per meeting
Counted by hand by one reader (Claude), not a score. The terms are explained in the [task README](../../README.md#results).

| | Item recall | Item precision | Item F1 | Evidence recall | Evidence precision | Evidence F1 |
|---|---|---|---|---|---|---|
| ES2011b | 7/12 (58%) | 7/19 (37%) | 45% | 7/12 (58%) | 7/15 (47%) | 52% |
| IS1008b | 1/8 (13%) | 1/18 (6%) | 8% | 2/2 (100%) | 2/2 (100%) | 100% |
| TS3004b | 4/8 (50%) | 4/22 (18%) | 27% | 5/18 (28%) | 5/10 (50%) | 36% |
| **All three** | 12/28 (43%) | 12/59 (20%) | 28% | 14/32 (44%) | 14/27 (52%) | 47% |

## Conclusion
`items` v002 does not do what it was written for, so the next experiments stay on v001. The rule "record both" worked where the
group discusses a question and then settles it (scroll wheel). For the other 4 items it did not: in 3 of them the model wrote
the same types as before.

There is a cost: fewer updates and three repeated topics. A likely reason is that "record both" pushes the model towards new
items, but one run cannot prove it.

One gold item more or less is within what a small change moves by chance: exp03 changed two items that had nothing to do with
its change. Three meetings read by hand are too few to choose between prompts. Next: run the exp03 setup on dev as the
baseline once the evaluator exists, and compare prompts there. If a prompt is tried before that, use a worked example in
`examples` rather than another rule.
