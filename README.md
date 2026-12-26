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
| [A](tasks/A-schema-loaders-eval/README.md) | Schema, loaders and evaluator (also P2's T0 foundation) | Ahmed Walled | in progress — loaders and splits done, evaluator + judge next |
| [B](tasks/B-standard-baseline/README.md) | Standard zero-shot baseline | Ahmed Walled | in progress — pipeline + prompt v001 done, pilot run done |
| [C](tasks/C-p2-b0-baseline/README.md) | P2-B0 baseline (T1) | Talaat | not started |
| [D](tasks/D-p2-ledger-writer/README.md) | P2 sequential writer with a ledger (T2) | Abo Dief | 5 pilot experiments done — **waiting for the evaluator (task A, Ahmed Walled)** |
| [E](tasks/E-p2-parallel-merge/README.md) | P2 parallel chunks + merge (T3) | Yasser | in progress — three pilot runs read by hand, not scored yet |
| [F](tasks/F-p2-position-tests/README.md) | Position tests (T4) | Talaat | not started |
| [G](tasks/G-p2-retrieval-errors/README.md) | Retrieval and selection error analysis (T5) | — | parked until C has output |

P2 team: start with **[concepts/p2-overview.md](concepts/p2-overview.md)**.

New task: copy `tasks/_template/` to `tasks/<ID>-<slug>/` and add a row here.

## Setup
Requires [uv](https://docs.astral.sh/uv/) (Python ≥ 3.11). Do not use pip or a hand-made venv.
```bash
uv sync            # creates .venv/ and installs dependencies from uv.lock
uv run pytest      # tests (no network)
uv sync --extra entailment   # only for configs with ledger.merge_model (task E); not on Intel Macs
```
API keys come from environment variables named in the config (`api_key_env`), never from files.

## Data
Local only, not in git. One folder per meeting:
```
data/AMI/<meeting_id>/{dialogueActs,abstractive,extractive,summlink}.json
```
Built from the AMI corpus JSON files (one folder per file type) with:
```bash
uv run python scripts/prepare_ami.py --src <ami-corpus folder> --dst data/AMI
```
Splits in `splits/ami.json`: `test` (20 meetings, run once per final setup), `dev` (20 meetings, split by team; all
tuning happens here) and `pilot` (3 dev meetings for first tries). See [concepts/ami-data-model.md](concepts/ami-data-model.md).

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

## Configs
- `configs/base/standard_ami.yaml` — base extraction config; `configs/base/judge.yaml` — judge config.
- `configs/base/p2_ledger_ami.yaml` — base config of the ledger writer (task D); `configs/smoke/` — checks that the code
  runs on a small hosted model, never reported.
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
