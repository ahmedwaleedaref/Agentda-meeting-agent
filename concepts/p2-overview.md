# P2 overview (team 2)

P2 is our multi-stage pipeline: **write** items, **retrieve** candidate evidence for each item, **select** the
evidence, then **check** the result. The standard pipeline (task B) does all of it in one LLM call; P2 splits
it into stages so each stage can be measured and improved on its own.

Read this page first, then your task README.

## Who does what

| Task | Question | Owner | Folder |
|------|----------|-------|--------|
| T0 Shared foundation | Can every task load, render, count, chunk and score the same way? | Ahmed Walled (+ Claude) | [A](../tasks/A-schema-loaders-eval/README.md) |
| T1 P2-B0 baseline | How well does the simplest P2 do, end to end? | Talaat | [C](../tasks/C-p2-b0-baseline/README.md) |
| T2 Sequential writer + ledger | Does a ledger carried across chunks beat B0's writer? | Abo Dief | [D](../tasks/D-p2-ledger-writer/README.md) |
| T3 Parallel chunks + merge | Do independent chunks plus a merge beat B0's writer, and how do they compare with T2? | Yasser | [E](../tasks/E-p2-parallel-merge/README.md) |
| T4 Position tests | Where in a chunk does the model lose evidence, and from which chunk size? | Talaat | [F](../tasks/F-p2-position-tests/README.md) |
| T5 Retrieval error analysis | When evidence is missed, is it retrieval or selection? | later (after T1) | [G](../tasks/G-p2-retrieval-errors/README.md) |

Order: T0 runs first, but nobody waits for all of it. Each task README has a **first step** that needs neither
the judge nor the chunk planner.

## How we work
1. **Start from P2-B0.** Build the baseline end to end first. Every addition (ledger, evidence slots,
   structural retrieval, chunk overlap, coverage audit) is a switch on top of B0, measured as B0 + switch
   against B0.
2. **Every design choice has a "because"**: a paper finding (paper + the finding) or a result we measured.
   A choice with neither is an experiment, not a default. The "because" lines go under **Decisions** in
   your task README.
   - Example: the writer returns operations and code builds the JSON, because in BooookScore a model editing
     its own running summary kept adding and rarely deleted, and the rewrite-and-compress step lost early
     content.
   - Example: no length filter on utterances, because QMSum dropped turns under 5 words, which deletes
     acceptances like "yeah, sounds good".
3. **One task, one question.** Each task names its question, what stays fixed, the metric and when it is done.
4. **Fixed in every run:** the same model (below), temperature 0, thinking off, versioned prompts. Tuning only
   on the **dev** split; the **test** split stays untouched.
5. **Small first.** Run on the `pilot` split (3 dev meetings) and read the output before running all of dev.
6. **Done means three things:**
   - a results table, split by evidence position wherever position applies (Lost in the Middle: one overall
     score hides where the model fails);
   - 20 failures read by hand, sorted into named categories, with a count per category;
   - one paragraph: what the result means, and what should be done next because of it.

Repo rules ([PROTOCOL.md](../PROTOCOL.md), [AGENTS.md](../AGENTS.md)):
- Each experiment is a folder `expNN_<slug>/` in your task, with a **full** `config.yaml` (no inheritance) and a
  `NOTE.md`.
- A number goes into a document only if the scripts produced it, cited by `pred_run_id` and `score_id`.
- A prompt file is never edited after a run used it; a change is a new `vNNN.md`.
- `predict.py` refuses to run with uncommitted files, so commit before every run.
- Work on your own branch, `<task ID>/<short-description>` (e.g. `D/ledger-ops`), and merge small pieces often:
  `runs.py` and `scripts/predict.py` are shared files.
- uv only, explicit loops (no comprehensions or lambdas), type hints, docstrings.

## Three terms everyone must share

**P2-B0, the baseline.** The P2 code with every addition switched off: the simplest P2 that still goes from
transcript to items with evidence.

| Part | P2-B0 | Full P2 design |
|------|-------|----------------|
| Writer | one call on the whole transcript, or plain chunks with no ledger | sequential chunks, a ledger, typed operations |
| Retrieval | top-k utterances by the item's description (BM25 or dense) | evidence slots per item type; four signals fused by rank |
| Selection | one LLM call per item picks its evidence | per slot: IDs → quote → verdict, then code checks |
| After evidence | unsupported items kept and flagged | support levels, dedup, graph validation, conflict adjudication |
| Extras | none | coverage audit, gap-fill, cue signals, rerank |

**Pre-evidence dedup: the same item written twice.** At the end of Stage 1, before retrieval, two draft items
may describe the same thing. Example: "Add a locator beep" is written in chunk 3, and the recap "so we keep
the key-finder beep" in chunk 6 is written again. Dedup merges them, so the item is searched once and its
evidence is not split across two copies. Clear cases are merged by code (same type, shared anchor utterance);
unclear ones go to one capped LLM call: "same item or different?".

**Conflict adjudication: two items that cannot both be true.** In Stage 4, after evidence, graph validation
finds items that contradict each other. Example: "We'll use a rubber case" in chunk 2, then "No, plastic,
rubber costs too much" in chunk 5. One capped LLM call per conflict picks from a closed set (keep both,
supersede, merge, uncertain), and code applies the choice.

Dedup handles the same thing said twice; adjudication handles two different things that contradict. A writer
with a ledger sees earlier items, so both steps should fire rarely; a writer on independent chunks sees
nothing earlier, so these steps are its merge. Neither is part of B0.

## Our data, measured
Counted with the Qwen3.8 tokenizer on the lines exactly as `render_transcript` writes them.

| Split | Meetings | Gold items (actions / decisions / problems) | Tokens, plain `u12 [B]` (mean / max) | Tokens, role + time (mean / max) |
|-------|----------|----------------------------------------------|--------------------------------------|----------------------------------|
| dev | 20 (ES2003, ES2011, IS1008, TS3004, TS3006; a–d) | 41 / 83 / 52 | 14.7K / 29.8K | 23.6K / 47.8K |
| test | 20 (do not touch) | 30 / 94 / 46 | 14.5K / 26.9K | 23.1K / 43.6K |
| all AMI | 139 | | 14.4K / 35.0K | 23.0K / 58.5K |

- An AMI meeting is about 6,000 words but about **14K tokens** as rendered: every line carries its ID and
  speaker, and markers such as `<disfmarker>` cost tokens (about 2.4 tokens per word).
- At a **4K core**, an average dev meeting is about 4 chunks (plain) or 6 (role + time); at 8K, about 2 or 3.
- **16K windows exist on AMI**: 7 of the 20 dev meetings are over 16K tokens plain.
- The `pilot` split (ES2011b, IS1008b, TS3004b) is part of dev.
- Proposals are not an AMI type, and the schema has no fields such as owner or state yet. On AMI, items are
  judged on description and evidence only.

## Rendering: your decision
`render_transcript(meeting, speaker_info, show_time)` writes `u12 [B]: text` by default.
`speaker_info: true` adds the role (`[B, Project Manager]`), `show_time: true` adds the start time
(`[02:13]`). Both are config switches. **Choose for your task and write the "because" under Decisions.**

If you start with role and time on, know the cost:
- prompts grow by about 60% (dev mean 14.7K → 23.6K tokens), so you get about 50% more chunks at the same core;
- **TS3006d (dev) becomes 47.8K tokens**: with the prompt and the answer it no longer fits a single 48K call,
  so any whole-meeting call (B0's writer, task B) fails on it;
- numbers only compare with runs that render the same way. Task B's standard runs use role and time **on**.

## Model and context
- Model: **Qwen3.8-27B, Unsloth UD-Q4_K_XL GGUF (4-bit)**, served by **llama.cpp v1.1.1** on a **Colab L4
  (24 GB)**, context **49,152 tokens (48K)**, temperature 0, thinking off (`enable_thinking: false`). Run it with
  [notebooks/colab_predict.ipynb](../notebooks/colab_predict.ipynb). The full FP8 model does not fit the L4.
- 48K fits every AMI dev and test meeting in one call when rendered plain, and every test meeting with role +
  time. Chunked writers (T2, T3) need far less.
- **Do not change the context or the KV-cache setting on your own.** A larger context alone does not change
  answers, only memory; but past about 64K (our estimate) the L4 needs a quantized KV cache, which does change answers
  slightly, so every earlier run would have to be redone to compare. The context for our own 1–2 hour meetings
  is decided once T4 reports and those meetings are counted.
- Structured output: the pipeline parses the JSON from the answer. JSON-schema-constrained output is a T0 item.
- Every LLM call is cached on disk (`.cache/llm/`, on Drive in the notebook), so a rerun is free.

## Getting started
```bash
git switch p2/team-setup          # or main, once this is merged
uv sync
uv run pytest                     # all tests must pass
```
1. Get the AMI data folder (`data/AMI/`, not in git) from Ahmed Walled, or build it with
   `scripts/prepare_ami.py` (see the root README).
2. Read [concepts/ami-data-model.md](ami-data-model.md) and [concepts/matching-and-metrics.md](matching-and-metrics.md).
3. Read the standard pipeline as the example of a pipeline: `src/agentda/pipelines/standard.py` (one LLM
   call), `src/agentda/pipelines/common.py` (rendering, JSON parsing, short-ID mapping),
   `src/agentda/llm/client.py` (the cached LLM call), `scripts/predict.py` (how a pipeline is chosen by
   `pipeline.name`).
4. A new pipeline = a new module in `src/agentda/pipelines/`, one `elif` in `scripts/predict.py`, new config
   options as **optional fields with defaults** in `PipelineConfig` (`src/agentda/runs.py`), and prompts in
   `prompts/<pipeline>/v001.md`.
5. Copy `tasks/_template/experiments/exp00_slug/` for your first experiment, and run on `pilot` first.
