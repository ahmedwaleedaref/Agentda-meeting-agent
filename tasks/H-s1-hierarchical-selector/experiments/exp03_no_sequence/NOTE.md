# exp03 — no_sequence

**Question:** what does the sequence layer buy on our task? (The PDF's QMSum note: QMSum's ablation showed little
effect, but its labels were whole topic regions; ours depend on a reply's neighbour.)
**Change:** `model.sequence_layers: 0` (each utterance is scored from its own vector + speaker features);
`hardware: Kaggle T4`. Compared with exp02 (same everything else).
**Setup:** DeBERTa-v3-base (fine-tuned) · no sequence layer · weighted BCE · train 97 meetings · dev 20 meetings · v1
**Decision rule (written before the runs):** the sequence layer is kept if exp02 beats exp03 on dev average
precision by more than 2 seed standard deviations; the recall-by-distance table shows where the difference comes from
(expected: short replies at distance 1–5).
**Runs:** train — · score — (no run yet)

## Result
—

## Conclusion
—
