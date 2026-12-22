# H — P1 stage S1: utterance selector
Owner: Ahmed Walled

## Goal
For every dialogue act of a meeting, decide whether it could be evidence for any item (yes / no), tuned for
recall, as the first stage of pipeline P1 (selector → grouper → writer). Scored by utterance-level
P / R / F1 against the union of gold evidence IDs; recall is the headline.

## Status
Scaffold. Code ported from Intelligent_meeting_system (`smi`, branch C1/encoder-baseline @ 1fefa4d) for
design A; new parts are stubs that raise `NotImplementedError`. Nothing has run.

| Part | File | State |
|------|------|-------|
| Labels (union of gold evidence) | `src/agentda/selector/labels.py` | stub |
| Design A dataset / collator / sampler / loader | `selector/dataset.py`, `collator.py`, `sampler.py`, `loader.py` | ported |
| Design A model, optimizer, scheduler, train, predict | `selector/model.py` | ported |
| Prediction files | `selector/predictions.py` | ported |
| P / R / F1 | `selector/metrics.py` | `prf_from_sets` ported, the rest stubs |
| Designs B / C (chunk dataset, chunk collator, hierarchical model) | `dataset.py`, `collator.py`, `hierarchical.py` | stubs |
| Config | `selector/config.py`, `configs/base/selector_ami.yaml` | fields done, loader stub |
| Scripts | `scripts/train_selector.py` (training core ported), `scripts/score_selector.py` | partly stub |

## Decisions
- Designs A, B, C; D (decoder student on teacher labels) dropped for now — owner's call.
- C is B with a ±k window per utterance (a config switch), built only if A's recall collapses beyond ±k — the
  test from the S1 design document.
- smi code is copied, not imported — different repo and tooling (pip vs uv), and AGENTS.md style (no lambdas
  or comprehensions).
- Train on the `train` split (97 meetings, official AMI training set, scenario series), choose the epoch and the
  threshold on `dev`, test once — split by team like dev, so no team is in two splits.
- Label = 1 if the utterance is in any gold evidence set (action items, decisions, problems) — the S1 question
  is "evidence for any item"; on AMI that is 3.4% of utterances (3,885 / 115,388, all 137 meetings with gold).
- Best epoch = highest dev F1 of "yes" at argmax, with smi's `macro_f1_over` — same mechanism as C1; the
  low recall threshold is chosen afterwards on dev scores.
- Own scripts, run folders (`runs/selector/`) and results file (`results/selector.csv`), separate from
  `predict.py` / `score.py` — S1 outputs utterance scores, not items, so the judge does not apply.
- torch / transformers are an optional uv extra (`selector`) — the LLM-pipeline tasks do not need them.

## Experiments
| Exp | Question | Runs (train · score) | Result | Status |
|-----|----------|----------------------|--------|--------|
