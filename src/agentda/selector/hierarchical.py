"""Designs B and C: utterance encoder -> sequence Transformer over a chunk -> one score per utterance.

New (no smi counterpart: smi/models/hierarchical.py is a two-stage cascade, a different thing).
Scaffold only.
"""

import torch
from transformers import PreTrainedModel


class HierarchicalSelector(torch.nn.Module):
    """
    h_i = SequenceTransformer( proj( u_i ⊕ speaker_emb(s_i) ⊕ f_i ) + pos(i) ) ,  logits_i = linear(h_i)
    u_i : [CLS] state of utterance i from the utterance encoder (B: the utterance alone ; C: with its +-k window)
    s_i : meeting-relative speaker index ; f_i : same speaker as the previous utterance (0 / 1)

    forward returns logits of shape [N, num_labels] (N = utterances in the batch, all chunks flattened), one row
    per utterance like design A's [B, num_labels], so the loss and record code of model.train / model.predict
    can be reused; only the batch-to-model call differs (more inputs, no ``.logits``).
    """

    def __init__(
        self,
        encoder: PreTrainedModel,
        num_labels: int,
        max_speakers: int,
        num_layers: int,
        num_heads: int,
        max_chunk_size: int,
        freeze_encoder: bool,
    ) -> None:
        """
        encoder        : the utterance encoder (AutoModel, e.g. DeBERTa-v3-base)
        num_labels     : 2 (labels.LABELS)
        max_speakers   : size of the speaker embedding table
        num_layers     : sequence Transformer layers
        num_heads      : attention heads of the sequence layers
        max_chunk_size : utterances per chunk, for the positional encoding
        freeze_encoder : True = cheaper, weaker (memory on Kaggle T4s)
        """
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        speaker_index: torch.Tensor,
        same_as_prev: torch.Tensor,
        chunk_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """See collator.ChunkBatch for the shapes. Returns logits [N, num_labels]."""
        raise NotImplementedError
