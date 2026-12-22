# Protocol

How work, experiments and numbers are organised in this repo.

## Tasks
- Folder `tasks/<ID>-<slug>/`, one owner each, listed in the root README task table.
- Task README = entry point with 4 sections: Goal, Status, Decisions (one line each, with a reason),
  Experiments index table. Current state, not history.
- Work serving an existing task's goal = experiment in that task. New goal = new task (copy `tasks/_template/`).

## Experiments
- Folder `expNN_<slug>`, numbered within the task. Reserve the number by adding its row to the task README
  (direct docs-only commit allowed).
- Each folder holds exactly `config.yaml` and `NOTE.md`.
  - `config.yaml` is a **full config**: copy `configs/base/standard_ami.yaml` and edit it. There is no
    inheritance; the NOTE's **Change** line lists by hand what differs from the base config.
  - No code in experiment folders: new behaviour goes into `src/` behind a config option whose default keeps
    old behaviour.
- A prompt change = new prompt file + new experiment.
- Done = NOTE has result + conclusion and the index row is filled. Negative/null results are written up the same
  way. A bad run is marked in the NOTE, never deleted.

## Numbers
- A number goes into a NOTE, README, report or paper only if `scripts/predict.py` + `scripts/score.py` produced
  it; cite both `pred_run_id` and `score_id`. Notebook output alone does not count.
  - Exception, the S1 selector (task H): it outputs utterance scores, not items, so its numbers come from
    `scripts/train_selector.py` + `scripts/score_selector.py` (runs in `runs/selector/`, rows in
    `results/selector.csv`); cite its run id and score id the same way.
- Prompt iteration may happen outside the protocol only on a **dev** set (a few train meetings), never on test.
  A result enters a NOTE only after a clean run through the scripts.
- Run and scoring folders are never edited by hand.
- Prompt files are never edited after they have been used in a run; a change is a new file (`v002.md`).

## Data and docs
- Datasets are versioned, never edited in place; each run records the data version (`dataset.data_version`).
- Task docs link to `concepts/` instead of explaining concepts. A concept note exists only if a task links to it.
- Branches: `<taskID>/<short-description>`.
