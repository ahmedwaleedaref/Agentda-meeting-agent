# exp01 — bm25_gold_queries

**Question:** when the item description is perfect (the gold one), how much of its gold evidence does BM25 put in the menu?
**Change:** retrieval only, run with `scripts/retrieval_recall.py`; no LLM, so it does not start from the base extraction
config. Every gold description is one query; the lines of its meeting are ranked by BM25.
**Setup:** no model · no prompt · no judge · bm25s 0.3.17 (Lucene BM25, k1 1.5, b 0.75), no stop words, no stemming · dev · v1
**Runs:** — (no run from a commit yet)

## Result
—

## Conclusion
—
