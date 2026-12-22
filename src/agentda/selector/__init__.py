"""S1 selector (pipeline P1, task H): per utterance, could this be evidence for any item? yes / no.

Separate from the item pipelines: own configs (configs/base/selector_ami.yaml), own scripts
(scripts/train_selector.py, scripts/score_selector.py), own run folders and own results file.
Scored by utterance-level P / R / F1 against the union of gold evidence IDs; recall is the headline.

Designs (see tasks/H-p1-s1-selector/README.md):
    A  windowed cross-encoder         dataset.UtteranceWindowDataset + collator.SegmentCollator + model.py
    B  hierarchical (utt -> sequence) dataset.MeetingChunkDataset + collator.ChunkCollator + hierarchical.py
    C  hybrid = B with a +-k window around each utterance (a config switch on B, built only if A needs it)

Most of the code is ported from Intelligent_meeting_system (package ``smi``), branch C1/encoder-baseline,
commit 1fefa4d. Each ported function says where it came from. Stubs raise NotImplementedError.
"""
