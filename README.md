# Agentda meeting agent

Extracts structured items from meeting transcripts — **action items**, **decisions** and
**problems** — each with a short description and the IDs of the utterances that support it,
and evaluates them against AMI gold annotations.

v0: one dataset (AMI, test split), one pipeline (`standard`: a single zero-shot LLM call over
the whole meeting), and an evaluator (LLM judge + greedy matching).

How work, experiments and numbers are organised: **[PROTOCOL.md](PROTOCOL.md)**.

## Tasks
| ID | Title | Owner | Status |
|----|-------|-------|--------|
| [A](tasks/A-schema-loaders-eval/README.md) | Schema, loaders and evaluator | `<owner>` | in progress — loaders done, evaluator not yet |
| [B](tasks/B-standard-baseline/README.md) | Standard zero-shot baseline | `<owner>` | in progress — run scripts done, LLM client + pipeline not yet |
| [H](tasks/H-s1-hierarchical-selector/README.md) | S1 selector, Design B (hierarchical) | Ahmed Nader | in progress — exp01–exp05 run; default chunk 128, dev AP 0.176, recall 0.90 at 35% selected |

New task: copy `tasks/_template/` to `tasks/<ID>-<slug>/` and add a row here.

## Setup
Requires [uv](https://docs.astral.sh/uv/) (Python ≥ 3.11). Do not use pip or a hand-made venv.
```bash
uv sync            # creates .venv/ and installs dependencies from uv.lock
uv run pytest      # tests (no network)
```
API keys come from environment variables named in the config (`api_key_env`), never from files.

The S1 selector (task H) needs torch: `uv sync --extra selector` adds the `smi` package
(from the [Meeting-Intelligent-System-](https://github.com/ahmedwaleedaref/Meeting-Intelligent-System-) repo, tag
`smi-v0.1.0`) with torch and transformers. Without the extra, its model and metric tests are skipped.

## Data
Local only, not in git. One folder per meeting:
```
data/AMI/<meeting_id>/{dialogueActs,abstractive,extractive,summlink}.json
```
Built from the AMI corpus JSON files (one folder per file type) with:
```bash
uv run python scripts/prepare_ami.py --src <ami-corpus folder> --dst data/AMI
```
The test split (20 meetings) is in `splits/ami.json`. See [concepts/ami-data-model.md](concepts/ami-data-model.md).

## Run
**1. Predict** (calls the extraction model):
```bash
uv run python scripts/predict.py --config tasks/B-standard-baseline/experiments/exp01_zero_shot_ami_test/config.yaml
uv run python scripts/predict.py --run runs/<pred_run_id>     # resume an interrupted run
```
- The git tree must be clean (commit your config first); `--allow-dirty` overrides this and is recorded.
- The standard pipeline sends the whole meeting in one prompt: serve the model with a 48k context
  (`vllm serve <model-id> --max-model-len 49152`).
- API keys: put them in `.env` (see `.env.example`, git-ignored) and run with `uv run --env-file .env …`.
- On Colab: [notebooks/colab_predict.ipynb](notebooks/colab_predict.ipynb) starts llama-server (or vLLM) inside the runtime
  (`127.0.0.1`, no tunnel), runs `predict.py` and writes run folders and the LLM cache to Google Drive.

**2. Score** (calls only the judge; can be repeated on the same predictions):
```bash
uv run python scripts/score.py --run runs/<pred_run_id> --judge-config configs/base/judge.yaml
```
Each scoring adds a new `scores/sNN_…` folder and one row to `results/results.csv`.
See [concepts/matching-and-metrics.md](concepts/matching-and-metrics.md).

**Selector (task H)** — train, predict, score (see `src/agentda/selector/runs.py` for the run folder):
```bash
uv run --extra selector python scripts/make_train_split.py --data-root data/AMI      # once: adds "train" to splits/ami.json
uv run --extra selector python scripts/train_selector.py --config tasks/H-s1-hierarchical-selector/experiments/exp01_frozen/config.yaml --seed 42
uv run --extra selector python scripts/score_selector.py --run runs/<run_id> --split dev
uv run --extra selector python scripts/predict_selector.py --run runs/<run_id> --split test --allow-test   # once per final setup
uv run --extra selector python scripts/analyze_selector.py --split dev --run runs/<run_id> --review ES2011b  # error analysis, read-only
```
On Kaggle (2× T4): [notebooks/kaggle_selector.ipynb](notebooks/kaggle_selector.ipynb). Each scoring adds a row to
`results/selector.csv`.

## Configs
- `configs/base/standard_ami.yaml` — base extraction config; `configs/base/judge.yaml` — judge config.
- An experiment's `config.yaml` is a **full copy** of the base config, edited (no inheritance).

## Prompts
`prompts/standard/vNNN.md` (extraction), `prompts/judge/vNNN.md` (judge).
**A prompt file is never edited after it has been used in a run.** A change is a new file (`v002.md`) and a
new experiment. Each run stores the prompt's hash, so an edit is detectable.

## Run folders
```
runs/<pred_run_id>/                    YYYY-MM-DD_HHMM_<config name>_<model name>
├── config.yaml                        exact copy of the config used
├── meta.json                          git commit, model, prompt + hash, split, data version, tokens, failures…
├── predictions/<meeting_id>.json
├── pred_info/<meeting_id>.json
└── scores/<score_id>/                 sNN_<judge prompt version>_<matching>
    ├── score_meta.json
    ├── matches/<meeting_id>.json
    └── metrics.json
results/results.csv                    one row per scoring (in git)
```
`runs/` is local only. Run and scoring folders are never edited by hand or overwritten.
