# F — Position tests (T4)
Owner: Talaat

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** where in a chunk does the model lose evidence, and from which chunk size? The answer sets the core
size T2 (task D) and T3 (task E) should use.

**Run in this order:**
1. **Pure retrieval by ID** at 4K, 8K and 16K: give a window of transcript, ask for the text of given utterance
   IDs. A cheap gate: if the model fails at 16K, no task runs at 16K.
2. **Evidence position at a fixed size:** take gold items, fix the window (4K / 8K / 16K) and slide it so the
   same evidence lands at 10, 30, 50, 70 and 90% of the window, in natural order. Ask for that item's evidence.
   Vary position and length separately: growing the window around fixed evidence changes both at once. AMI
   gold misses recaps, so check "wrong" answers by hand before counting them.
3. **Many items in one call:** all types in one call / one call per type / one call per item (given the gold
   item, so an oracle), on the full transcript and on a window. Plot recall against where the evidence sits
   and against the item's place in the output; together they separate fatigue (late items degrade evenly)
   from recency displacement (late items with evidence at the meeting's end degrade most).
4. **Instructions before vs after the transcript × reasoning on vs off:** four runs scored by position. If
   reasoning flattens the middle drop and placement does not, reasoning helps on our task. Whatever the
   result, put the schema first and repeat it at the end.

Tests 1 and 2 set the chunk size directly; tests 3 and 4 are more general but tell T2 and T3 how much to put in
one call.

**Window sizes on AMI:** all three sizes can be cut from dev meetings. Rendered plain, all 20 dev meetings are
over 4K tokens, 17 over 8K and 7 over 16K (with role + time, more reach 16K). Use dev meetings only.

**Measure:** recall by position, and the best–worst gap as a single robustness number.

**Done when:** one plot per test, 20 failures read for tests 2 and 3, and one paragraph recommending a core size.

## Status
**Test 1 (copy by ID): the pilot run (exp01) works.** Next: exp02 on dev.
```bash
uv run python scripts/probe.py --config tasks/F-p2-position-tests/experiments/exp01_copy_pilot/config.yaml --dry-run
```
`--dry-run` needs the AMI data but no model: it writes the prompts, with the expected answers, to read. On Colab set
`SCRIPT = "scripts/probe.py"` in the notebook. Code: `src/agentda/probe.py`. It needs neither the judge nor the chunk planner.

Test 1 asks one line per call, at 5 positions of a 4K, 8K and 16K window. Every answer gets a label: correct ·
wrong line · changed text · invented · no answer.

**Open question (agree with Ahmed Walled before the first numbers):** PROTOCOL says a number counts only if
`predict.py` and `score.py` produced it, but these probes are not item extraction. They need their own script
that records the config, git commit, prompt hash and outputs the same way a run folder does.

**Reasoning on (test 4):** it changes `extra_body` (`enable_thinking: true`) and needs a larger `max_tokens`.
Keep everything else fixed.

## Decisions
- Test order 1 → 4 — test 1 is a cheap gate; there is no point testing evidence at a size where the model cannot
  even copy text by ID.
- Position varied at a fixed window size — Lost in the Middle: accuracy is highest when the relevant text is at
  the start or end and lowest in the middle (GPT-3.5, 20 documents: 75.8% at the start, 53.8% in the middle,
  below the 56.1% it scored with no documents); a larger window bought capacity, not better use of it.
- Rendering: plain — tasks D and E use plain lines, and the core size we recommend is for them.
- Test 1, pass rule: at least 95% exact copies overall and 90% at every position — set by Talaat before exp02, so the result
  cannot influence it; about 1 mistake in 20 is allowed, but no weak position. Not yet confirmed by Ahmed Walled.
- Test 1, one line per call — several lines in one call would mix in the order of the output, which is test 3's question.
- Test 1, the same meetings for every size — otherwise a difference between sizes could be a difference between meetings.
- Test 1, targets have 8 words or more, no markers, and are not repeated in the window — a model that reads the wrong
  "Yeah ." would look correct.
- Lines keep the IDs of the full meeting — the chunks of tasks D and E show them the same way.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp01](experiments/exp01_copy_pilot/NOTE.md) | Does the copy-by-ID probe work on real meetings (pilot)? | `2026-12-25_1309_exp01_copy_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | Yes: 34 of 35 lines copied exactly, all labels right | done |
| [exp02](experiments/exp02_copy_dev/NOTE.md) | Test 1: at which window sizes can the model copy a line by its ID (dev)? | — | — | planned |
