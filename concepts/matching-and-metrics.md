# Matching and metrics

How predicted items are compared with gold items. Code: `src/agentda/eval/`.

## 1. Matching (which predicted item is which gold item)
- Items are matched **only within the same type**: gold decisions vs predicted decisions, etc.
- An **LLM judge** decides whether a gold and a predicted description refer to the same item (`yes`/`no`).
  It has its own config (`configs/base/judge.yaml`) so it stays fixed while extraction models change,
  and its answers are cached. Only the final pairs are saved, not every yes/no answer.
- **Greedy matching:** gold items are visited in file order; each takes the first unused predicted item the
  judge accepts. Each item is in at most one pair.

**Known issue.** Greedy can miss a better assignment:
```
judge says:  G1–P1 yes, G1–P2 yes, G2–P1 yes, G2–P2 no
greedy:      G1 takes P1 → G2 has nothing left        → TP = 1
best:        G1–P2, G2–P1                             → TP = 2
```
**Planned fix:** ask the judge about every gold × predicted pair, then use maximum bipartite matching
(`scipy.optimize.linear_sum_assignment`). The matching method is recorded in every score (`matching: greedy`).

## 2. Item P/R/F1
Per type and overall, **micro-averaged**: add up counts over all meetings, then compute once.
```
TP     = number of matched pairs
P      = TP / n_pred        R = TP / n_gold        F1 = 2·P·R / (P + R)
```
Each is defined as **0 when its denominator is 0** (e.g. no predictions → P = 0).
A gold meeting with no prediction file counts as an empty prediction.

Example: TP = 3, n_gold = 6, n_pred = 5 → P = 3/5 = 0.6, R = 3/6 = 0.5, F1 = 0.6/1.1 ≈ 0.545.

## 3. Evidence P/R/F1
Computed over **matched pairs only**, comparing the two evidence ID lists as **sets**.
- Pairs whose **gold evidence is empty** (unlinked gold items, see
  [AMI data model](ami-data-model.md)) are **excluded**; how many is reported (`n_evidence_pairs_excluded`).
  Otherwise a missing gold link would count as a model error.
- Reported two ways:
  - **`evidence_macro`**: P/R/F1 per pair, then the mean over pairs — every *item* counts equally.
  - **`evidence_micro`**: add up TP_ev, n_gold_ev, n_pred_ev over pairs, then compute once — every
    *evidence ID* counts equally.
```
pair A: gold = 10 IDs, pred = the same 10   → pair F1 = 1
pair B: gold = {u20},  pred = {u21}         → pair F1 = 0
macro F1 = (1 + 0)/2 = 0.5
micro:   TP = 10, n_gold = 11, n_pred = 11 → P = R = F1 = 10/11 ≈ 0.91
```

## 4. Invalid evidence IDs
IDs the model gives that are not in the transcript (hallucinated) are dropped before scoring and counted
(`n_invalid_ids` in `metrics.json` and `invalid_ids` in `results/results.csv`).

## Not used
No ROUGE or other n-gram metrics.
