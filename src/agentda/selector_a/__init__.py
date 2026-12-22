"""S1 selector, Design A (windowed cross-encoder): per utterance, could it be evidence for any item?

Pure modules (no torch): ``labels``, ``config``, ``dataset``, ``sampler``, ``metrics``, ``runs``.
Torch modules (need the ``selector-a`` extra): ``collator``, ``model``, ``train``.
"""
