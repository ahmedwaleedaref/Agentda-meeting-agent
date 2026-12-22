# H — S1 selector, Design B (hierarchical)
Owner: Ahmed Nader

## Goal
S1 of pipeline P1: for every dialogue act of a meeting, decide whether it could be evidence for any item
(action item, decision, problem), tuned for recall so S2 and S3 never lose evidence they cannot recover.
Design B encodes each utterance alone, then a Transformer over a chunk of utterance vectors scores every utterance.

## Status
- Done: `agentda.selector` (gold, features, chunks, model, training loop, threshold, metrics), scripts
  `train_selector.py`, `predict_selector.py`, `score_selector.py`, `make_train_split.py`; train split (97 meetings,
  25 teams) in `splits/ami.json`; base config `configs/base/selector_b.yaml`; Kaggle notebook
  `notebooks/kaggle_selector.ipynb`; exp01–exp04 configs and notes.
- Done: exp01 (frozen encoder): AP 0.141 ± 0.003, recall 0.90 at 42% selected; the chain works on Kaggle.
- Done: exp02 (fine-tuned, 1 chunk per step): AP 0.145 ± 0.048, unstable (one seed did not learn); not adopted.
- Done: exp05 (fine-tuned, 8 chunks per step): AP 0.167 ± 0.002, recall 0.90 at 35.8% selected; adopted.
- Done: exp03 (no sequence layer): AP 0.150 ± 0.010; the layer is kept.
- Done: exp04 (chunks of 128): AP 0.176 ± 0.004, recall 0.90 at 35.3% selected; failed its rule, adopted by the
  owner. Current default: `configs/base/selector_b.yaml` (fine-tuned, chunk 128, 4 chunks per step).
- Done: dev error analysis of exp04 (`scripts/analyze_selector.py`): see the exp04 NOTE, section Analysis.
- How the current model behaves (interpretation of that analysis, not measured directly): it scores how much
  product-relevant content an act carries on its own, close to AMI's notion of summary-worthy; it does not separate
  a proposal from an adopted decision; and it gives little weight to context, so short replies and continuations
  of split sentences score low. The long acts that carry an item's content are kept; the misses that lose
  information are short acts whose meaning depends on the act before, often the reply that settles a kept
  proposal. How much it keeps per meeting follows the amount of design discussion, not the number of items.
- Next: give each dialogue act the context it lacks, within Design B.

## Decisions
- Gold = union of summlink evidence over action items, decisions and problems — what S1 is scored on; "abstract"
  sentences are not items.
- Train / dev / test split by team (AMI series), never by meeting — one team's meetings share people and task.
  Dev = official AMI dev scenario series, train = every other scenario series outside dev and test.
- Speaker = index by first appearance + "same speaker as previous"; AMI roles are never used — role embeddings
  teach shortcuts ("PM utterances are decisions") that break on our meetings.
- Weighted BCE with `pos_weight` = negatives / positives in train (about 28) — 3.4% of dialogue acts are evidence.
- Best epoch by dev average precision; threshold = highest one reaching recall 0.90 on dev — S1 is tuned for
  recall, and a threshold-free metric is the right one to pick weights on.
- Inference chunks overlap by half and each utterance is scored in its most central chunk — no utterance is
  judged from a chunk edge when a better chunk exists.
- Encoder DeBERTa-v3-base, lr 1e-5, fp16, fused AdamW (the smi C1/D1 recipe); new layers at 1e-4 —
  they start from scratch. Shared code (`build_optimizer` with `group_lrs`, `build_scheduler`, `prf_from_sets`)
  comes from the `smi` package (the `selector` extra), not a copy.
- Recall by distance uses the nearest other utterance of the same gold item — AMI has no proposal/response roles,
  so this stands in for reply-to-proposal distance.
- 3 seeds (42, 43, 44) per experiment; numbers are mean ± std over seeds.
- Fine-tuned runs step on about 512 utterances (8 chunks of 64, or 4 of 128), not one chunk: with ~2 positives
  per chunk at weight 28, one-chunk steps trained unstably (exp02); 8-chunk steps are stable and better (exp05).
- Chunks of 128 (exp04), adopted by the owner although the pre-written rule failed: AP 0.176 against 0.167, every
  seed better, gain at distance 1; recall above 30 turns did not rise (59 gold, about one utterance lower).
- The sequence layer stays (exp03): without it AP is 0.018 lower and two of three seeds degrade after epoch 0.
  The rule's "2 seed stds" is read with exp05's std (owner's decision after the runs).

## Experiments
| Exp | Question | Runs (train · score) | Result | Status |
|-----|----------|----------------------|--------|--------|
| [exp01](experiments/exp01_frozen/NOTE.md) | Frozen encoder, whole meeting in one pass: does the chain work, and what is a cheap first number? | 3 runs · s01_dev | AP 0.141 ± 0.003 · R 0.90 at 42.0% selected · R@20% 0.597 | done |
| [exp02](experiments/exp02_finetune/NOTE.md) | Fine-tuned encoder, chunks of 64: how much does fine-tuning add? | 3 runs · s01_dev | AP 0.145 ± 0.048 (seeds 0.176 / 0.090 / 0.168) · unstable · not adopted | done |
| [exp03](experiments/exp03_no_sequence/NOTE.md) | No sequence layer (vs exp05): what does it buy on our task? | 3 runs · s01_dev | AP 0.150 ± 0.010 vs exp05 0.167 ± 0.002 · layer kept (steadier training, not distance-1 recall) | done |
| [exp04](experiments/exp04_chunk128/NOTE.md) | Chunks of 128 (vs exp05): does more reach help long-distance evidence? | 3 runs · s01_dev | AP 0.176 ± 0.004 · R 0.90 at 35.3% selected · ">30" recall fell (rule failed) · adopted by owner | done |
| [exp05](experiments/exp05_finetune_accum8/NOTE.md) | exp02 with 8 chunks per optimizer step: is the instability the step size? | 3 runs · s01_dev | AP 0.167 ± 0.002 · R 0.90 at 35.8% selected · R@20% 0.657 · stable · adopted | done |
