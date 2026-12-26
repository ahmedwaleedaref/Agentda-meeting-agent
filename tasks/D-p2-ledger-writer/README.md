# D — Sequential writer with a ledger (T2)
Owner: Abo Dief

> [!IMPORTANT]
> **Ahmed Walled: task D is waiting for task A.** Five pilot experiments are done, but none of them has a score.
> 1. **Evaluator and judge.** The five functions in `src/agentda/eval/eval_meet_ann.py` and `is_match` in
>    `src/agentda/eval/judge.py` are still empty. Without them we read every result by hand, which is not possible for the 20
>    dev meetings.
> 2. **Chunk planner and token counter.** We cut meetings with a stand-in (`src/agentda/pipelines/chunks.py`). If yours cuts in
>    other places, our runs have to be repeated. **Question for you:** may we run dev with the stand-in, or should we wait?
>
> **Please also look at** our small changes to shared code: `llm/client.py` (each call reports its `cache_key`), `runs.py` and
> `scripts/predict.py` (the new pipeline, and a hash for every prompt file).
>
> The story behind this is in [Status](#status).

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** does carrying a ledger from chunk to chunk beat B0's writer on items whose evidence crosses a
chunk boundary, without creating duplicates?

**Build** (a new pipeline, e.g. `p2_ledger`):
- [x] Per chunk, in order: static prefix (task, scheme definitions, 3–4 hard examples, the operations) |
      ledger view | chunk.
- [x] The LLM returns **operations only** (`new_item`, `update`, `mention`, `cancel`, `link`); code checks them,
      assigns IDs, applies them to the ledger and logs every rejected operation. The model never writes the
      final JSON.
- [x] The ledger drops nothing: completed items stay (they are link targets and context for later items). The
      view shows open items in full.
- [ ] After the last chunk: closure (proposals still pending → no response).
- [ ] Retrieval and selection reused from T1 (task C) unchanged, so only the writer differs.
- [x] No dedup step at first: measure duplicates, fix them only if they show up.

**Measure** (dev at a 4K core, against T1 at the same setting): item recall by position; recall of items whose
evidence spans two chunks; duplicate rate by position in the meeting (recaps cluster at the end); share of
rejected operations.

**Limit on AMI:** AMI has no proposals and the schema has no proposal type, so the ledger's main job (a proposal
waiting for its reply across a chunk boundary) cannot be scored on AMI. Here the ledger is judged on decisions,
action items, problems and duplicates. Proposals need the new type in the schema, the evaluator, the prompt and
the `results.csv` columns, and are measured on our own meetings.

**Failure categories to start from:** duplicate from a missed mention · wrong item updated · pending proposal
never answered · operation rejected by the gates.

**Done when:** the comparison table, 20 failures read and counted, one paragraph on whether the ledger earns its
cost.

## Status
**In short:** the ledger works. It stops the model from recording the same topic twice, and it corrects decisions that change
later in the meeting. It does not help the model find more of the items that the human annotators wrote down: in all five
experiments we find 11 or 12 of 28 (**item recall 39–43%**, F1 23–29%, evidence recall 33–50%, all counted by hand). The next step
is a run on the 20 dev meetings, and that needs the evaluator from task A.

### Why we do this
A meeting is too long to read well in one go, so we cut it into chunks and the model reads them one after another. But a model
that reads only one chunk does not know what was said before. It may record the same decision twice, or miss that a decision was
changed. The **ledger** is its memory: a list of the items found so far, shown to the model with every new chunk. We want to know
whether this memory is worth it.

### The five experiments in brief
All five experiments use the same three pilot meetings and the same model. Each changes one thing. The annotators' own list for
these meetings, the **gold items**, has 28 entries. The main line is exp00 → exp02 → exp03 → exp04. **Only exp01 has no ledger**;
it is a side test to see what the ledger does.

| | Ledger | Worked examples in the prompt | Quote check | Item definitions |
|---|---|---|---|---|
| exp00, zero-shot ledger | yes | **no** | exact | v001 |
| exp01, no ledger | **no** | yes | exact | v001 |
| exp02, ledger | yes | yes | exact | v001 |
| exp03, tolerant quotes | yes | yes | **tolerant** | v001 |
| exp04, new definitions | yes | yes | tolerant | **v002** |

To see what the examples do, compare exp00 with exp02. To see what the ledger does, compare exp01 with exp02. exp00 and exp01
differ in both, so comparing them directly does not show which one made the difference.

| | We asked | We found |
|---|---|---|
| [exp00](experiments/exp00_zero_shot_ledger_pilot/NOTE.md) | How far does the ledger get with instructions only, without worked examples (zero-shot)? | About as far as with them. The examples change how problems are worded, not clearly what is found. |
| [exp01](experiments/exp01_no_ledger_pilot/NOTE.md) | What happens without the ledger? | The model repeats itself, and keeps old decisions next to the new ones: the remote is "for people over forty" *and* "for people under forty". |
| [exp02](experiments/exp02_ledger_pilot/NOTE.md) | With worked examples: what changes when the model sees the ledger? | No more repeats, and the changed decision is corrected. But it finds just as many gold items as before. |
| [exp03](experiments/exp03_tolerant_quotes_pilot/NOTE.md) | Our quote check threw away real items. Does a more tolerant check fix that? | Yes, all three came back. But the model then left out two others, so the total hardly changed. |
| [exp04](experiments/exp04_items_v002_pilot/NOTE.md) | Many gold items were recorded as the wrong type. Does a clearer definition in the prompt help? | No. One of the five items we aimed at came back, and the model started to repeat itself again. |

### Results
These numbers were **counted by hand by one reader (Claude). They are not scores**; the evaluator will replace them.
- **Recall:** how much of the annotators' list we found. This is the number we care about most.
- **Precision:** how much of what we wrote is on that list. It is low partly because that list is short: most of our
  other items are valid too, but not on it (last row).
- **F1:** recall and precision in one number.
- **Evidence** numbers compare the cited transcript lines, only for the gold items we found.
- An item counts as found only if the type is right too. Items found in part do not count.

**All three meetings together**

|  | exp00<br>ledger, zero-shot | exp01<br>**no ledger**, examples | exp02<br>ledger, examples | exp03<br>ledger, tolerant quotes | exp04<br>ledger, new definitions |
|---|---|---|---|---|---|
| **Item recall** | **12/28 (43%)** | **11/28 (39%)** | **11/28 (39%)** | **11/28 (39%)** | **12/28 (43%)** |
| … decisions | 9/14 | 9/14 | 8/14 | 8/14 | 8/14 |
| … problems | 1/7 | 0/7 | 1/7 | 1/7 | 1/7 |
| … action items | 2/7 | 2/7 | 2/7 | 2/7 | 3/7 |
| Item precision | 12/54 (22%) | 11/67 (16%) | 11/54 (20%) | 11/55 (20%) | 12/59 (20%) |
| **Item F1** | **29%** | **23%** | **27%** | **27%** | **28%** |
| **Evidence recall** | **13/39 (33%)** | **10/28 (36%)** | **15/30 (50%)** | **15/30 (50%)** | **14/32 (44%)** |
| Evidence precision | 13/38 (34%) | 10/24 (42%) | 15/34 (44%) | 15/34 (44%) | 14/27 (52%) |
| **Evidence F1** | **34%** | **38%** | **47%** | **47%** | **47%** |
| Gold items found only in part | 4 | 6 | 7 | 7 | 8 |
| Topics recorded again by a later chunk | 1 | 9 | 0 | 0 | 3 |
| Written items that are valid | 48 of 54 | 59 of 67 | 49 of 54 | 50 of 55 | 51 of 59 |

**Item recall per meeting**

|  | exp00<br>ledger, zero-shot | exp01<br>**no ledger**, examples | exp02<br>ledger, examples | exp03<br>ledger, tolerant quotes | exp04<br>ledger, new definitions |
|---|---|---|---|---|---|
| ES2011b | 7/12 (58%) | 6/12 (50%) | 7/12 (58%) | 7/12 (58%) | 7/12 (58%) |
| IS1008b | 2/8 (25%) | 1/8 (13%) | 1/8 (13%) | 1/8 (13%) | 1/8 (13%) |
| TS3004b | 3/8 (38%) | 4/8 (50%) | 3/8 (38%) | 3/8 (38%) | 4/8 (50%) |
| **All three** | **12/28 (43%)** | **11/28 (39%)** | **11/28 (39%)** | **11/28 (39%)** | **12/28 (43%)** |

**Evidence recall per meeting**

|  | exp00<br>ledger, zero-shot | exp01<br>**no ledger**, examples | exp02<br>ledger, examples | exp03<br>ledger, tolerant quotes | exp04<br>ledger, new definitions |
|---|---|---|---|---|---|
| ES2011b | 6/12 (50%) | 5/10 (50%) | 8/12 (67%) | 8/12 (67%) | 7/12 (58%) |
| IS1008b | 3/11 (27%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| TS3004b | 4/16 (25%) | 3/16 (19%) | 5/16 (31%) | 5/16 (31%) | 5/18 (28%) |
| **All three** | **13/39 (33%)** | **10/28 (36%)** | **15/30 (50%)** | **15/30 (50%)** | **14/32 (44%)** |

Precision and F1 per meeting are in the note of each experiment. The [exp00 note](experiments/exp00_zero_shot_ledger_pilot/NOTE.md#gold-items-by-meeting)
lists all 28 gold items and shows which experiment found which.

**What the numbers say:**
- **Recall hardly moves:** 39% to 43% in all five experiments. One gold item more or less is 4 points and can be chance.
- **The ledger helps precision, not recall.** exp02 finds as many gold items as exp01 but writes 13 items fewer, so F1 rises from
  23% to 27%.
- **Evidence recall is higher with the ledger** (exp01 36%, exp02 50%), but part of that is a different set of found items. On the 9
  items both found it is 10 against 12 of 26 lines.
- **Problems are the weakest type:** at most 1 of 7 is found.
- **IS1008b is the weakest meeting:** 3 of its 8 gold items are the tasks to present a concept next time, and no experiment
  finds them. Its evidence recall of 100% is a single item with two lines.

### What we conclude
1. **Keep the ledger.** It removes repeats and contradictions for 14% more prompt tokens and no extra time.
2. **The ledger is not where gold items get lost.** We followed all 17 gold items that exp02 missed or found only partly. In 14
   of them the mistake happens while the model reads the chunk: it writes nothing, picks another type, or words it wrongly. The
   full list is in the [exp02 note](experiments/exp02_ledger_pilot/NOTE.md#where-the-gold-items-were-lost).
3. **Our best setup is exp03:** the ledger, the tolerant quote check, and `v001` of every prompt.
4. **We cannot show yet that the worked examples help.** Zero-shot (exp00) finds as many items. It cites a little less of the gold
   evidence: 11 against 13 of 28 lines, on the 10 items both found. We keep the examples until dev decides.
5. **We stop changing prompts on the pilot.** Three meetings are too few: all five experiments find 11 or 12 gold items, so the
   differences can be chance, and we would only fit the prompt to these meetings.

### What we are waiting for
| We need | From | What it holds up |
|---|---|---|
| Evaluator and judge | Task A, Ahmed Walled | Every score, and any run on dev |
| Chunk planner and token counter | Task A, Ahmed Walled | Final dev runs that can be compared with tasks C and E |
| Retrieval and selection (built on branch `C/p2-b0`, not merged yet) | Task C, Talaat | The final comparison with the baseline |

**What we do next:** run the exp03 setup on the 20 dev meetings as our baseline and score it, with and without the worked
examples. Only then try new prompts, such as shorter updates (`update`).

### How to use the code
Code: `src/agentda/ledger/` (operations, ledger and checks, view, settings), `src/agentda/pipelines/p2_ledger.py`.
Switches: `pipeline.ledger` in the config. Every optional prompt part is a versioned file named there; leaving it out
switches the part off in the prompt and in the code. `meta.json` holds the counts of applied and rejected operations.

**Tracing a predicted item**, all in the meeting's `pred_info` file (example: the first decision):
1. `output_ids["decisions"][0]` → its ledger ID, e.g. `D5`.
2. `events` with `item: D5`, or with `D5` in `changes` → every operation that made or changed it, with the values before
   and after, and the chunk.
3. `usage` with that `chunk` → `cache_key`; `.cache/llm/<cache_key>.json` has the full prompt and answer. After a run on
   Colab, copy `.cache/llm/` back together with the run folder.

**Shared with Yasser (task E):** T3 uses the same static prefix without the ledger view. Keep the prefix in
its own prompt files (`prompts/p2_prefix/{task,items,examples}/`, agreed). Runs have used `v001`, so a change is a
new version for both of you. `items/v002` was tried in exp04 and is not used further.

**Hard examples** in the prefix come from AMI teams that are in neither dev nor test, so no tuning data leaks
into the prompt.

## Decisions
- Operations returned by the LLM, applied by code — BooookScore: incremental updating keeps context across
  chunks, but a free-text running summary rewritten and compressed by the LLM lost early content and produced
  the most duplication (2.12 vs 1.18 errors per sentence). A structured ledger edited by code tests whether
  that decoupling removes the problem.
- Proposal and acceptance in different chunks stay one item — Lost in the Middle and our scheme: both
  utterances are its evidence.
- Notes carried outside the window — context engineering: structured notes let a problem raised early be linked
  to its resolution later.
- 4K core on AMI — an average dev meeting is about 14.7K tokens plain, so 4K gives about 4 chunks; at 8K the
  ledger would carry little. Revisit once T4 recommends a core size.
- Rendering: plain lines, plus one speaker list with roles per prompt — AMI action items name people by role, so the
  model needs the roles; a four-line list gives them without the 60% longer transcript of role + time.
- First version: AMI's three item types, no proposals — AMI has no gold for them (see the limit above). Closure is
  therefore not built: it would have nothing to close.
- `update` may change the description and a problem's status — a later chunk often makes an item more precise, and
  the description is what is scored. The old wording stays in the operation log.
- A quote that is not in the cited utterances is searched up to 5 utterances away; if found there, those utterances join
  the evidence, else the operation is rejected — in the first smoke run all 4 rejected quotes were real, and 3 were in
  a line close to the cited one (the model cites the "yeah" and quotes the statement).
- `tolerant_quotes` (off by default) gives a quote without an exact match a second look: words may be missing where the model
  wrote "...", and stutters may be repaired, but "no" and "not" are never skipped — all 5 quotes rejected in exp01 and exp02
  were real and only tidied up. Operations let in this way are marked `tolerated_quote` in `events`.
- Code logs its own changes too, not only the model's operations — a link that resolves a problem, or an utterance added by
  the quote check, changed items in the first runs of exp01 and exp02 without a trace.
- One bad operation is rejected alone, and a chunk that fails twice is skipped — one mistake must not cost a meeting.
- Reference run with the ledger hidden (exp01) — B0 reads the whole meeting, so B0 against the ledger would mix the
  effect of chunking with the effect of the ledger.
- Recall, precision and F1 counted by hand until the evaluator exists — `PROTOCOL.md` wants numbers from `score.py` only, but the
  team needs to see now how the experiments differ. They are marked as hand-read everywhere and will be replaced by scores.
- Evidence = the utterances the writer cites, until task C's retrieval and selection exist — provisional, but it lets
  runs be scored.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp00](experiments/exp00_zero_shot_ledger_pilot/NOTE.md) | Starting point: the ledger writer, zero-shot: with the ledger, without worked examples (pilot) | `2026-12-25_2230_exp00_zero_shot_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | About as good as with them: 54 items, 1 repeated topic; item recall 43%, F1 29%; evidence recall 33% (read by hand) | run done, not scored |
| [exp01](experiments/exp01_no_ledger_pilot/NOTE.md) | Reference: the same writer with the ledger hidden (pilot) | `2026-12-25_0104_exp01_no_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | 67 items, 9 repeated topics; item recall 39%, F1 23%; evidence recall 36% (read by hand) | run done, not scored |
| [exp02](experiments/exp02_ledger_pilot/NOTE.md) | Does showing the ledger remove duplicates across chunks (pilot)? | `2026-12-25_0104_exp02_ledger_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | 54 items, no repeated topics; item recall 39%, F1 27%; evidence recall 50% (read by hand) | run done, not scored |
| [exp03](experiments/exp03_tolerant_quotes_pilot/NOTE.md) | Does the tolerant quote check bring back the items exp02 lost (pilot)? | `2026-12-24_2347_exp03_tolerant_quotes_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | All 3 back, but the model leaves out 2 others later; 55 items; item recall 39%, F1 27%; evidence recall 50% (read by hand) | run done, not scored |
| [exp04](experiments/exp04_items_v002_pilot/NOTE.md) | Do clearer item definitions bring back gold items recorded as another type (pilot)? | `2026-12-25_0006_exp04_items_v002_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | No: 1 of 5 targeted items, 3 repeated topics; item recall 43%, F1 28%; evidence recall 44% (read by hand) | run done, not scored |
