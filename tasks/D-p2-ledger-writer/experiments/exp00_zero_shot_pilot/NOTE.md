# exp00 — zero_shot_pilot

**Question:** how far does the ledger writer get with instructions only, zero-shot? It is the starting point of this task's
experiments: exp02 is the same setup plus five worked examples, so the difference between them is what the examples add.
**Change:** from [exp02](../exp02_ledger_pilot/NOTE.md): `prompts/p2_prefix/examples/v001.md` removed from `ledger.prefix`. The
definitions of the three item types and the explanation of the operations stay, as in the standard zero-shot prompt.
**Expected (written before the run):** the examples show cases that are easy to get wrong: a requirement from outside, an idea
nobody takes up, a condition, a task without an answer. Without them we expect fewer valid items and no more gold items than
in exp02 (49 of 54 valid; 11 of 28 found). A difference of one or two items can be chance.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
judge — (scored later) · greedy · pilot · v1
**Runs:** predict `2026-12-25_2230_exp00_zero_shot_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

It was run after exp04; the number shows its place in the story, not the date.

## Result
Counts from `meta.json`, next to exp02:

| | exp00, zero-shot | exp02, with 5 examples |
|---|---|---|
| Items | 54 | 54 |
| … decisions / problems / action items | 35 / 11 / 8 | 35 / 11 / 8 |
| Operations (rejected) | 68 (4) | 68 (4) |
| Applied | 54 `new_item`, 6 `update`, 4 `link` | 54 `new_item`, 7 `update`, 3 `link` |
| Prompt / output tokens | 63,052 / 6,719 | 68,404 / 6,562 |

Read against the transcript by one reader (Claude), as in exp02. This is not a score.

| | exp00 | exp02 |
|---|---|---|
| Gold items found (in part), of 28 | 12 (4) | 11 (7) |
| … decisions, of 14 / problems, of 7 / action items, of 7 | 9 / 1 / 2 | 8 / 1 / 2 |
| Topics recorded again by a later chunk (pairs) | 1 | 0 |
| Valid items | 48 of 54 | 49 of 54 |

**Gold items that differ:**
- Only found here: ES2011b scroll wheel (the question, then the decision, with a link) and IS1008b "all features now, or fewer
  first?" (P5 names both sides; exp02 asks only which features).
- Only found in exp02: ES2011b unclear requirements. The model wrote it here too, but the quote check rejected it.
- In part in exp02, missed here: IS1008b management's wishes unclear; nothing is proposed.

**The clearest difference is the wording of problems.** Without examples, 10 of 11 start with "The group needs to decide …" or "The
group discusses …" (22 words on average). With examples, all 11 are short questions such as "Whether to include …" (16 words).

**Rejected operations:** 4, all by the exact quote check, and all 4 quotes are real. The tolerant check of exp03 accepts them.

**Repeated topic:** ES2011b P4 and D12 both say that a scrolling disc replaces the number buttons. P4 is a decision written as a
problem.

**Not valid:** ES2011b P2 (questions one person lists in a talk), P4 (see above), D8 ("deferred", but the group drops the stand);
IS1008b D5 (one person's preference); TS3004b D7 (an idea left open), D11 ("why not?"). TS3004b D5 and D6 are valid, but still
give elderly users as the reason after the target group has changed.

## Conclusion
The expectation was wrong: without the examples the writer does about as well. One gold item more and one valid item fewer are
both within chance. So on the pilot we cannot show that the five examples help with **what** is found.

They do change **how** it is written: problems become short questions, like many of AMI's own. That may matter once a judge
compares descriptions, and it costs 8% more prompt tokens.

We keep the examples for now, because the other experiments and task E use them. Next: run both setups on dev when the evaluator
exists. If the examples do not help there either, remove them: a shorter prompt is the better one.
