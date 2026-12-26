# AGENTS.md

Instructions for coding agents (and humans) working in this repo.

## What this is
Agentda extracts **action items, decisions and problems** from meeting transcripts. Each item has a
short `desc` and `evidence` (IDs of the utterances that support it). v0 = AMI test split, one
zero-shot pipeline (`standard`), and an evaluator (LLM judge + greedy matching). Keep it simple:
no features, abstractions or item types beyond what is asked.
P2 (tasks C–G) builds a multi-stage pipeline on top: see `concepts/p2-overview.md`.

## Tooling: uv only
- Use **uv** for everything. Never `pip install`, never create a venv by hand (uv manages `.venv/`).
- Setup: `uv sync`
- Run code: `uv run python ...`, tests: `uv run pytest`
- Add a dependency: `uv add <pkg>` (dev: `uv add --dev <pkg>`). Commit `pyproject.toml` + `uv.lock`.
- Python ≥ 3.11, package `agentda`, src layout, hatchling build.

## Git
- Do **not** commit, push, or rename branches unless the owner explicitly asks.
- Never commit `data/`, `runs/`, `.cache/`, `.venv/` or API keys.

## Code style
- Type hints everywhere, small functions, docstrings on public functions.
- **Explicit loops instead of comprehensions**, no `lambda`, no clever one-liners:
  ```python
  utterances: list[Utterance] = []
  for act in acts:
      utterance = Utterance(...)
      utterances.append(utterance)
  ```
  Sort keys are small named functions (e.g. `_start_time`). Prefer plain `if/elif` over lookup
  tables + `getattr`. This applies to tests too.
- Schema changes: new fields are **optional with defaults**, so old files keep loading.
- **Write for a teammate who sees the code for the first time**; more lines are fine if they read faster:
  - Put a blank line between the steps of a function, and give a complex condition or value a name first.
  - Handle the special cases first and `return` or `raise` early, so the main path stays unindented.
  - Name things after what they hold (`quoted_ids`, `chunk_records`), not `data`, `result` or `tmp`.
  - Comments give the reason or an example; the code itself says what it does.
- Before writing a loader, pipeline, script or test, read the closest existing one and follow its structure.
- Extract a shared helper at the third use; two similar pieces of code may stay separate.

## Making a change
- **Small steps:** one logical change at a time, with `uv run pytest` passing before the next one starts.
- **Stay in scope:** change only what the task needs. Report other problems you notice to the owner. The style rules
  apply to new and changed code; old code is not rewritten just to match them.
- **Know why before you simplify:** odd-looking code often has a reason. Look in the task README's Decisions, the
  comments and `git log` first.
- **A refactor keeps behaviour identical:** the existing tests pass without edits. For pipeline code, also rerun a finished
  run's config from `.cache/llm/`: every call is a cache hit and the predictions are the same.
- Keep refactoring and behaviour changes apart, so each can be reviewed and committed on its own.

## Layout
```
PROTOCOL.md     rules for tasks, experiments, numbers, data and docs — follow it
configs/base/   standard_ami.yaml, p2_ledger_ami.yaml (base extraction configs), judge.yaml (judge config)
configs/smoke/  end-to-end checks on a small hosted model; never a result
prompts/        standard/vNNN.md (extraction), judge/vNNN.md (owner writes final version),
                p2_prefix/<part>/vNNN.md (shared by tasks D and E), p2_ledger/<part>/vNNN.md
splits/ami.json test, dev and pilot meeting IDs (official AMI full-corpus partition, source cited inside)
tasks/          <ID>-<slug>/README.md + experiments/expNN_<slug>/{config.yaml, NOTE.md}; _template/
concepts/       ami-data-model.md, matching-and-metrics.md, p2-overview.md
results/        results.csv — one row per scoring (in git)
src/agentda/    schema/, loaders/ami.py, llm/client.py, ledger/, pipelines/, eval/, prompts.py, runs.py
scripts/        prepare_ami.py, predict.py, score.py, check_merge.py (task E)
notebooks/      colab_predict.ipynb — predict.py on Colab, llama-server or vLLM inside the runtime (no tunnel), runs on Drive
tests/          pytest, no network; fixtures/toy/TOY01a is a hand-made AMI-format meeting
data/AMI/<meeting_id>/{dialogueActs,abstractive,extractive,summlink}.json   (local, not in git)
runs/<pred_run_id>/  config.yaml, meta.json, predictions/, pred_info/,
                     scores/<score_id>/{score_meta.json, matches/, metrics.json}   (local, not in git)
```

## Runs, configs and prompts
- Experiment configs are **full configs** (copy of `configs/base/standard_ami.yaml`, edited). No `base:` key,
  no merging/inheritance — don't add it.
- `pred_run_id` = `YYYY-MM-DD_HHMM_<config name>_<model name>`; `score_id` = `sNN_<judge prompt version>_<matching>`.
- `predict.py` refuses a dirty git tree (untracked files count) unless `--allow-dirty`; resume refuses if the
  git commit or prompt hash changed. `score.py` only scores runs with `status: finished`.
- Run and scoring folders are never overwritten or edited; each scoring is a new `scores/sNN_…` folder.
- Prompt files are never edited after use; a change is a new `vNNN.md`.
- `results/results.csv` columns = `runs.RESULTS_COLUMNS`; change both together.

## AMI data facts (verified on the corpus — don't "fix" these)
- `Utterance.id` = original dialogue-act ID (e.g. `ES2002a.B.dialog-act.dharshi.12`); gold evidence
  uses the same IDs, so evidence is compared as plain sets. `Meeting.id` = folder name (`ES2002a`).
- `summlink.json` **omits** abstractive sentences with no links. Items come from `abstractive.json`,
  evidence from `summlink.json`; unlinked items get `evidence = []`.
- Items with text `*NA*` / `NA.` / `*NA*.` mean "none of this type" and are **dropped** by the loader
  (counted as `placeholders_dropped`).
- Types: `actions` → `action_items`, `decisions` → `decisions`, `problems` → `problems`;
  `abstract` (and `progress`) skipped; any other type is an error.
- Test split = 20 meetings (ES2004, ES2014, IS1009, TS3003, TS3007; a–d). EN2002 is in the official
  test set but has no gold annotations.
- Dev split = 20 meetings (ES2003, ES2011, IS1008, TS3004, TS3006; a–d), split by team; the IB dev series has no
  summlink. All tuning happens on dev; `pilot` (ES2011b, IS1008b, TS3004b) is part of it.
- Rendered transcripts are much longer than word counts suggest: about 14K tokens per meeting plain, 23K with role +
  time (Qwen3.8 tokenizer); see `concepts/p2-overview.md`.
- Speaker roles come from `attributes.role` (PM/ME/UI/ID → "Project Manager", "Marketing Expert",
  "User Interface Designer", "Industrial Designer"); missing only in IB4003. AMI has **no speaker names**
  (`attributes.participant` is an anonymous code like `FEE013`), so `speaker_name` is always `None`.
- Keep `extractive.json`: it is needed for a planned analysis of false-positive evidence.

## Evaluation decisions
- Items are matched only within the same type. Greedy matching (see the NOTE above `match_greedy`).
- The evaluator calls the LLM judge (`eval/judge.py:is_match`) **directly** — no injectable match
  function, no fake judge. Judge yes/no answers are **not** recorded; only final pairs.
- Item P/R/F1: micro-averaged over meetings; P/R/F1 = 0 when the denominator is 0.
- Evidence P/R/F1 over matched pairs, excluding pairs with empty gold evidence (count reported),
  reported both as `evidence_macro` (mean over pairs) and `evidence_micro` (summed counts).
- No ROUGE / n-gram metrics.
- Unit tests cover only pure functions (`prf`, `evidence_f1`); every expected number is computed
  by hand and shown as arithmetic in a comment. Never derive expected values by running the code.

## LLM
- OpenAI-compatible client (`openai.OpenAI(base_url=..., api_key=...)`); works with local vLLM or llama-server.
- API keys come from environment variables named in the config (`api_key_env`), never from files.
- Responses are cached on disk in `.cache/llm/`.
- The standard pipeline sends the whole meeting in one prompt. Longest test meeting (TS3007d), Qwen3.8
  tokenizer: 26.9k tokens plain, 43.6k with speaker role + start time (on by default). Serve the
  model with a 48k context (`--max-model-len 49152`).
