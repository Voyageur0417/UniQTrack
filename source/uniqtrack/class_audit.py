"""Diagnostic person-channel ranking. Production code does not import this module."""
import torch


def person_channel_topk(logits, k):
    """Same stable argsort as foreground_topk, scored by class index 0 only."""
    if not 0 < k <= logits.shape[-2]:
        raise ValueError('Insufficient encoder candidates for requested K; no fake padding')
    return torch.argsort(logits[..., 0], dim=-1, descending=True, stable=True)[..., :k]
