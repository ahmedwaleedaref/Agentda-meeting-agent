# exp04 — chunk128

**Question:** does more reach help? 8% of train evidence utterances are more than 64 turns from their nearest
partner in the same item, 5% more than 128. Chunks of 128 put more partners in the same pass. Does it fit a T4?
**Change:** `train.chunk_size: 128`; `model.grad_checkpointing: true` (memory); `train.grad_accum_steps: 4` (4 × 128 = about 512
utterances per optimizer step, the same as exp05's 8 × 64); `hardware: Kaggle T4`. Compared with exp05 (chunk 64);
the step settings were changed from exp02's before any run, after exp02 trained unstably with 1 chunk per step.
**Setup:** DeBERTa-v3-base (fine-tuned) · 2 sequence layers · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** chunk 128 is adopted if dev recall in the ">30" distance bucket rises
and overall dev average precision does not drop by more than 1 seed standard deviation.
**Runs:** train `2026-12-22_0020_exp04_chunk128_seed42`, `2026-12-22_0036_exp04_chunk128_seed43`, `2026-12-22_0044_exp04_chunk128_seed44` · score `s01_dev` of each (Kaggle notebook `agentda-s1b-exp03-exp04`, version 1, commit d6e6f8f)

## Result
Dev, 20 meetings, 623 gold of 17,401 dialogue acts; `results/selector.csv`. Mean ± std over seeds 42, 43, 44.

| | exp05 (chunk 64) | exp04 (chunk 128) |
|---|---|---|
| Average precision | 0.167 ± 0.002 | **0.176 ± 0.004** (0.181 / 0.174 / 0.174) |
| Selected at τ (recall 0.90) | 35.8% | 35.3% ± 0.3% |
| Precision at τ | 0.090 | 0.091 |
| Recall at 10% / 20% / 30% budget | 0.445 / 0.657 / 0.823 | 0.449 / 0.660 / 0.835 |
| Pair recall | 0.672 | 0.656 ± 0.016 |

| Recall by distance | 1 | 2 | 3–5 | 6–10 | 11–30 | >30 | alone |
|---|---|---|---|---|---|---|---|
| exp05 | 0.852 | 0.896 | 0.882 | 0.926 | 0.958 | 0.949 | 0.959 |
| exp04 | 0.877 | 0.893 | 0.886 | 0.894 | 0.942 | 0.932 | 0.959 |

- The ">30" bucket falls on every seed (0.949 / 0.932 / 0.915 against exp05's 0.966 / 0.932 / 0.949). It holds 59
  gold utterances, so 0.017 is one utterance; the mean drop is about one utterance.
- Every exp04 seed beats every exp05 seed on AP. The gain is at distance 1 (0.852 → 0.877).
- Memory check: 3.7 GB peak with gradient checkpointing on the largest chunk (128 utterances). 345–352 s per epoch
  (exp05 261–271 s), about 24 minutes per run.

## Conclusion
By the rule chunk 128 is **not** adopted: recall in the ">30" bucket falls (0.949 → 0.932) instead of rising,
although AP does not drop (it rises by 0.009, 2–4 seed stds). The owner overrode the rule after the runs:
chunk 128 is adopted for its better AP, recall at small budgets and distance-1 recall. More reach did not help
far-apart evidence, as the rule expected; the likely gain is fewer training chunk edges (an utterance at a chunk's
start trains without its predecessor, half as often with 128). The base config now uses chunk 128, 4 chunks per
optimizer step and gradient checkpointing.

## Analysis (dev)
Error analysis of the three exp04 runs above on dev, read-only. Every number below is printed by:
```
uv run --extra selector python scripts/analyze_selector.py --split dev \
    --run runs/2026-12-22_0020_exp04_chunk128_seed42 --run runs/2026-12-22_0036_exp04_chunk128_seed43 \
    --run runs/2026-12-22_0044_exp04_chunk128_seed44 --review ES2011b --review IS1008d --review TS3004b
```
Means over the 3 seeds unless a seed is named. τ is each run's dev threshold for recall 0.90 (0.446 / 0.278 / 0.248);
the reviews also show τ for recall 0.95 (0.285 / 0.126 / 0.121). Both are picked on dev and measured on dev.

**Length explains most of the ranking.**

| Ranking | AP | Recall in top 20% | Recall in top 35.3% |
|---|---|---|---|
| Random | 0.034 | 0.18 | 0.33 |
| Position in meeting (late = high) | 0.042 | 0.23 | 0.45 |
| Words per dialogue act | 0.123 | 0.61 | 0.83 |
| exp04 | 0.176 | 0.66 | 0.88 |

Inside each length bin the model's AP is about twice the bin's evidence rate (11–20 words: 0.196 vs 0.096;
21+: 0.270 vs 0.146), so it adds content signal beyond length.

**Short acts are rarely evidence; the misses are mid-length.**

| Words | Acts | Evidence | Recall at τ |
|---|---|---|---|
| 1–2 | 6,137 | 1 | 0.33 (the one act) |
| 3–5 | 3,622 | 45 (7%) | 0.60 |
| 6–10 | 3,962 | 184 (30%) | 0.84 |
| 11–20 | 2,899 | 279 (45%) | 0.95 |
| 21+ | 781 | 114 (18%) | 0.99 |

**Many false positives are in AMI's extractive summary.** All 623 evidence acts are in it (summlink links summary
acts to items). Of the acts that are not evidence, those S1 keeps are in the summary 33–34% of the time (1,909 of
5,578 for seed 42), those it drops 3.1–3.6%; of the 300 highest-scoring non-evidence acts, 153–164 are in it. Against
gold evidence plus the extractive summary, precision at τ would be about 0.40 instead of 0.091 (seed 42).

**Labels inside split sentences are inconsistent.** A split sentence = consecutive acts of one speaker where the
earlier act has no `.`, `?` or `!`. Of split sentences that contain evidence, 9% have every piece linked (dev 18 of
201, train 80 of 877); in the others, 218 of 553 pieces (dev) and 918 of 2,133 (train) are linked. Giving every
piece of a split sentence the sentence's highest score raises recall at distance 1 (0.877 → 0.898) but lowers AP
(0.176 → 0.137) and raises the share selected at recall 0.90 (35.3% → 41.9%): the unlinked pieces become false
positives.

**Gold items.** At τ (seed 42), 167 of 171 dev items have at least one evidence act kept. The four that have none
are in IS1008a (1), IS1008d (2) and TS3004b (1).

**What reaches S2 under other selections.**

| Selection | Share kept | Act recall | Items touched | Items fully kept |
|---|---|---|---|---|
| τ for recall 0.90 | 35.3% | 0.900 | 0.982 | 0.735 |
| τ + 1 act after each kept act | 57.8% | 0.935 | 0.988 | 0.813 |
| τ + 2 acts after | 71.7% | 0.958 | 0.998 | 0.885 |
| τ + 1 act before and 1 after | 71.7% | 0.950 | 0.988 | 0.848 |
| Lower τ, keep 45% | 45.0% | 0.964 | 0.996 | 0.891 |
| Lower τ, keep 57.8% | 57.8% | 0.994 | 1.000 | 0.979 |

At the same share kept, a lower threshold keeps more evidence and more whole items than adding neighbours: the
acts after a kept act are mostly backchannels, while the missed evidence mostly scores just under τ.

**Reviews of three dev meetings** (read by hand; which miss matters is the reviewer's judgement).
- *ES2011b* (651 acts, 26 evidence, 12 items): kept 37–38%; every item touched on every seed. All seeds drop
  "It's easy to implement ." (supporting reason; the three acts carrying the locator decision are kept) and three
  acts of the laptop-trouble problem ("Um , how do I put this", "Could you just plug it back into hers",
  "What's function ?"; three other acts of that item are kept). Seed 43 also drops "We probably leave that ."
  (0.23, τ 0.278), the answer that decides "no stand"; the question is kept, so without the answer the
  decision cannot be read off.
- *IS1008d* (589 acts, 29 evidence, 11 items): kept 37–39%. The decision "LCD display included, microphone on the
  side" loses "it can be on the side somewhere ." on every seed (0.24 / 0.05 / 0.01); it continues
  "I mean it doesn't have to be on the flip ," (kept, 0.91, not linked). Its other evidence act,
  "Yeah , the sides maybe is good .", is kept only by seed 43 at recall 0.90 and by all seeds at 0.95. The
  action item "Marketing Expert begins the marketing plan after production" rests on one act,
  "and uh let's leave it to the Ed for later for once production is over" (0.42 on seed 42, τ 0.446). The other
  9 items are fully kept, including the budget problem and the testing-time disagreement (7 acts each). At recall
  0.95 all seeds touch 11 of 11 items.
- *TS3004b* (1,246 acts, 48 evidence, 7 items): kept 38–39%. The action item "Marketing Expert will prepare a
  report on trendwatching" rests on "you know what you have to do ." and "Trendwatching ." and has none kept on
  seeds 42 and 44 (both kept at recall 0.95). "We definitely should use it . Um" (teletext decision) is dropped by
  seed 44; the other teletext acts are kept. The other misses are reactions ("Oh sorry about that .",
  "That kinda changes the whole situation .") and asides in a 16-act item. Short replies inside a clear decision
  are kept: "Yeah , I think so ." (0.78–0.83). At recall 0.95 all seeds touch 7 of 7 items; 42.9–45.1% kept.
- Across the three meetings, the long acts that carry an item's content are kept. The misses that lose
  information are short acts whose meaning depends on the act before ("We probably leave that .",
  "Yeah , the sides maybe is good .", "Trendwatching ."), often the reply that settles a proposal whose
  proposal is kept.

**Reading of the model's behaviour** (interpretation of the above, not measured directly): it scores how much
product-relevant content an act carries on its own, close to AMI's notion of summary-worthy; it does not separate a
proposal from an adopted decision, and it gives little weight to context, so replies and continuations score low.
How much it keeps per meeting (23.8% to 46.8% at the same τ) follows the amount of design discussion, not the
number of items.
