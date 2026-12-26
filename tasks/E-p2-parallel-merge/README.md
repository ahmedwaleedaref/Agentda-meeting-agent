# E — Parallel chunks + merge (T3)
Owner: Yasser

Read [concepts/p2-overview.md](../../concepts/p2-overview.md) first.

## Goal
**Question:** do independent chunks plus a merge step beat B0's writer, and compared with T2 (task D), do they
trade fewer duplicates for more contradictions?

**Build** (task D's pipeline with the ledger hidden, plus a merge):
- [x] The same prompt prefix as T2, without the ledger view; each chunk is written on its own.
- [x] **Merge step = pre-evidence dedup:** items of the same type merge if each description entails the other.
- [ ] Retrieval and selection reused from T1 (task C) unchanged.
- [ ] Switch: cut chunks at topic shifts instead of a fixed size, to see if it reduces split exchanges.
- [ ] Switch: chunk overlap (0 vs about 1K tokens, read-only), tested here first, since independent chunks are
      where overlap should matter.
- [ ] Conflict adjudication only if the contradiction count below shows it is needed.

**Measure** (same split and 4K core as T2): everything T2 measures, plus contradictions counted by code rules:
an agreed decision with no accepted proposal; a resolved issue with no decision; a proposal left at no response
whose reply sits in the next chunk. (The proposal rules need our own meetings; on AMI, count what the three
AMI types allow.)

**Failure categories to start from:** exchange split across chunks · duplicate the merge missed · two different
items wrongly merged · contradiction left in the output.

**Done when:** the comparison table with T1 and T2, 20 failures read and counted, one paragraph on which writer
to keep and why.

## Status
Baseline built: every chunk written on its own, then duplicates merged by an entailment model. Tested without an LLM
(`tests/test_merge.py`); the merge itself is checked on gold items (`scripts/check_merge.py`).
Three pilot runs were read by hand: exp00 without and exp01 with the worked examples, and exp02, which is exp00 with the
tolerant quote check. exp00 and exp01 find 11 of 28 gold items and miss the same 11, which task D's zero-shot run with the
ledger misses too. exp02 brings back the one that the exact quote check rejected and finds 12. Of the 10 still missed, our
definition excludes 2 and the other 8 are lost when the model reads the chunk. Problems are the weakest type: 1 of 7 is found.
Real duplicates are rare: 2 in exp01, none in exp00. Of the 4 merges in these two runs 3 were wrong (exp02 repeats
exp00's), so the merge should not run on dev unchanged.
**Next:** how the model reads the chunk, together with Abo Dief because the prompts are shared. `v001` is used, so a change is a
`v002` file, and prompts are compared on dev.

Waiting on: the evaluator and judge (task A) for any score; retrieval and selection (task C) for the final comparison.

Code: the writer is task D's `p2_ledger` pipeline with `ledger.view: null`; the merge is `src/agentda/ledger/merge.py`,
switched on by `ledger.merge_model`. It needs `uv sync --extra entailment` (torch, transformers); in the Colab notebook set
`UV_EXTRAS = "--extra entailment"`. The extra has no version for Intel Macs, so there the merge runs only on Colab.
`pred_info` keeps every merged item with the ID it was merged into, and lists under `entailed_pairs` the merged pairs and
the pairs in which only one description entails the other.

**Later, one switch at a time, each only if the run before shows it is needed:** a better merge · chunk overlap · topic
cuts · conflict adjudication.

**Shared with Abo Dief (task D):** the prefix files in `prompts/p2_prefix/` are agreed. After a run uses one, a change is
a new version for both of us.

## Decisions
- Success is gold items found and our items valid by our definitions, not a count close to gold — AMI's gold is one
  annotator's selective summary, so many correct items have no gold (design, §13.9). Extra items are checked by hand.
- Prompt rules come from the item definitions, not from patterns in AMI — its meetings are scripted role play, so a rule
  such as "tasks come at the end" would fit AMI and not our own meetings.
- Zero-shot with the merge before any change to the writer (exp00) — the counterpart of task D's zero-shot with the ledger, so
  the two methods are compared from the same starting point.
- exp00 and exp01 use the exact quote check, as task D's exp00 — so the examples, or the ledger, are the only difference. The
  exact check rejected 2 of 69 items in exp01, both real. Task D's `tolerant_quotes` accepts all 69 quotes and rejects every
  one in which a word is replaced by an invented one; exp02 tests it.
- Independent chunks + merge as the rival to the ledger — BooookScore: hierarchical merging beat incremental
  updating on every error type except inconsistency, and weaker models lost far more with incremental (a drop
  of 6.6 points for GPT-4, about 17 for GPT-3.5 and Mixtral), because each hierarchical call does one simple job.
- Expect split state — BooookScore read for meetings: a proposal in chunk 2 and "yeah, let's do that" in chunk 3
  become two items; a task cancelled in chunk 5 cannot delete the one written in chunk 2. The contradiction
  count measures this.
- The merge reads descriptions only, not the cited utterances — the simplest version first (BooookScore's merge also saw only
  the summaries).
- Rendering: plain lines plus the speaker list, as in task D — the two writers only compare on the same input.
- A switch on task D's writer, not a second pipeline — D's exp01 is then this writer with the merge off: same prompts,
  same chunks, and with the same LLM cache its answers are reused.
- Merge by meaning, with [microsoft/deberta-large-mnli](https://huggingface.co/microsoft/deberta-large-mnli): two items are the
  same if each description entails the other — Kuhn, Gal and Farquhar,
  [Semantic Uncertainty](https://arxiv.org/abs/2302.09664), ICLR 2023: they group answers that mean the same this way, with a
  DeBERTa-large model fine-tuned on MNLI. No threshold to choose: the model's top label decides. They compared short answers
  to one question, not meeting items, so we checked it on dev first (`scripts/check_merge.py`): of 290 pairs of different gold
  items of the same type, it joins none, and 3 entail in one direction only. On real output (exp00, exp01) it found 1 of 2
  duplicates and made 3 wrong merges, one of them in both runs.
- Two items are duplicates only if neither says something the other does not — a merge that drops a detail loses a
  decision. It is also what the both-directions rule tests.
- One-way entailment is logged, not merged — one item says more than the other, so they are separate.
- Action items that name different people are never merged — the design's rule; the model can confuse two tasks that differ
  only in the owner.
- Not by shared or adjacent anchors — without overlap, items from different chunks never share an utterance, and a recap is far
  from the original. Inside a chunk the rule does harm: of 290 pairs of different gold items of the same type on dev, 9 share
  an utterance (same script).
- Not by an LLM call — it can be biased, can miss duplicates and adds complexity.
- The model's "contradiction" label is not used — it gives it to many pairs of gold items that do not conflict, so it cannot
  count contradictions.
- torch 2.14.1 and transformers 5.20.1, as in tasks H and I — this model's code in that transformers version uses
  `torch.jit.script`, which torch 2.16 removed.

## Experiments
| Exp | Question | Runs (predict · score) | Result | Status |
|-----|----------|------------------------|--------|--------|
| [exp00](experiments/exp00_zero_shot_pilot/NOTE.md) | Starting point: how far do independent chunks + merge get zero-shot, without worked examples (pilot)? | `2026-12-26_1110_exp00_zero_shot_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | As good as with them: 11 of 28 gold items found, 6 in part; 61 of 67 items valid; 1 merged, wrongly (read by hand) | run done, not scored |
| [exp01](experiments/exp01_entailment_merge_pilot/NOTE.md) | Does merging by entailment remove the duplicates of independent chunks (pilot)? | `2026-12-22_2253_exp01_entailment_merge_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | 11 of 28 gold items found, 6 in part; 58 of 67 items valid; 3 merged, 2 of them wrong (read by hand) | run done, not scored |
| [exp02](experiments/exp02_tolerant_quotes_pilot/NOTE.md) | Does the tolerant quote check bring back the item exp00 lost (pilot)? | `2026-12-26_1238_exp02_tolerant_quotes_pilot_Qwen3.8-27B-UD-Q4_K_XL` · — | Yes, and nothing else changes: 12 of 28 gold items found, 6 in part; 62 of 68 items valid; same wrong merge as exp00 (read by hand) | run done, not scored |
