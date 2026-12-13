# AGENTS.md

Instructions for coding agents (and humans) working in this repo.

## What this is
Agentda extracts **action items, decisions and problems** from meeting transcripts. Each item has a
short `desc` and `evidence` (IDs of the utterances that support it). v0 = AMI test split, one
zero-shot pipeline (`standard`), and an evaluator (LLM judge + greedy matching). Keep it simple:
no features, abstractions or item types beyond what is asked.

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

## Layout
```
configs/        run config (standard_ami_test.yaml) + judge config (judge_v001.yaml)
prompts/        standard/v001.md (extraction), judge/v001.md (owner writes final version)
splits/ami.json test meeting IDs (official AMI full-corpus partition, source cited inside)
src/agentda/    schema/, loaders/ami.py, llm/client.py, pipelines/, eval/, runs.py
scripts/        prepare_ami.py, predict.py, score.py
tests/          pytest, no network; fixtures/toy/TOY01a is a hand-made AMI-format meeting
data/AMI/<meeting_id>/{dialogueActs,abstractive,extractive,summlink}.json   (local, not in git)
runs/<run_id>/  predictions/, pred_info/, matches/, config.yaml, meta.json, metrics.json (local)
```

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
- OpenAI-compatible client (`openai.OpenAI(base_url=..., api_key=...)`); works with local vLLM.
- API keys come from environment variables named in the config (`api_key_env`), never from files.
- Responses are cached on disk in `.cache/llm/`.
- The standard pipeline sends the whole meeting in one prompt (longest test meeting ≈ 16.5k
  tokens): serve the model with a 32k context (`--max-model-len 32768`).
