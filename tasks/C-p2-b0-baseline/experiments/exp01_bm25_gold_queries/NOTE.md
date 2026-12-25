# exp01 — bm25_gold_queries

**Question:** when the item description is perfect (the gold one), how much of its gold evidence does BM25 put in the menu?
**Change:** retrieval only, run with `scripts/retrieval_recall.py`; no LLM, so it does not start from the base extraction
config. Every gold description is one query; the lines of its meeting are ranked by BM25.
**Setup:** no model · no prompt · no judge · bm25s 0.3.17 (Lucene BM25, k1 1.5, b 0.75), no stop words, no stemming · dev · v1
**Runs:** `2026-12-25_2039_exp01_bm25_gold_queries_bm25` (no `score.py`: there are no predicted items to score)

## Result
Share of the gold evidence lines that are in the first 5, 10 or 20 lines of the ranking:

| Gold items | Items | Evidence lines | @5 | @10 | @20 | Best possible @10 |
|---|---|---|---|---|---|---|
| all | 171 | 668 | 16.5% | 21.9% | 28.4% | 88.0% |
| action items | 40 | 73 | 46.6% | 56.2% | 67.1% | 100.0% |
| decisions | 79 | 205 | 22.4% | 27.8% | 35.6% | 100.0% |
| problems | 52 | 390 | 7.7% | 12.3% | 17.4% | 79.5% |

- 108 of 171 items have at least one evidence line in a menu of 10.
- @10 by the position of the evidence line in the meeting (five equal parts): 17.3% · 25.0% · 18.1% · 15.3% · 33.1%.
- 121 of the 668 evidence lines share no word with the description, so BM25 cannot find them at any menu size.
- 5 gold items have no evidence and are left out.

## Conclusion
Word search misses most of the evidence even with perfect descriptions, worst for problems: the speakers use other words than the
annotators ("special color" / "we can make it yellow"). Selection cannot repair this, because it only sees the menu. BM25 stays as
B0's retrieval, the simple version to beat; the next retrieval to test is search by meaning (dense).
