"""Independent recover-gate candidate. Production Lifecycle is not modified.

Legacy returns the production inputs unchanged. CandidateB is used only when
constructed with mode 'CandidateB'. A low post-decoder score removes the current
frame from the production candidate set. The track id remains, Kalman is not
called here, and expiry stays at the existing retention count.
"""
from dataclasses import replace
import torch
from .config import CFG


class RecoverGatePolicy:
    def __init__(self, mode='Legacy'):
        if mode not in ('Legacy', 'CandidateB'):
            raise ValueError('Recover gate mode must be Legacy or CandidateB')
        self.mode = mode

    def apply(self, states, observations, reliability, validity=None):
        if self.mode == 'Legacy':
            if validity is not None:
                raise ValueError('Legacy keeps the production inputs and ignores no extra score')
            return reliability, list(observations), {'block_active': 0, 'block_recover': 0}
        if validity is None or len(validity) != len(states) or len(observations) != len(states):
            raise ValueError('CandidateB requires one finite validity score per existing track')
        if not torch.isfinite(validity).all():
            raise ValueError('CandidateB validity must be finite')
        scores = reliability.clone()
        gated = list(observations)
        counts = {'block_active': 0, 'block_recover': 0}
        for index, state in enumerate(states):
            if float(validity[index]) >= CFG.reliability_low:
                continue
            if state.state == 'active':
                scores[index] = 0
                counts['block_active'] += 1
            elif gated[index].valid() and float(gated[index].confidence) >= CFG.confidence:
                gated[index] = replace(gated[index], confidence=gated[index].confidence.new_zeros(()))
                counts['block_recover'] += 1
        return scores, gated, counts


def kalman_consistency_scores(states, observations):
    """Online score in [0, 1]. IoU of the current box and this frame's Kalman box.

    The low decision reuses CFG.reliability_low (0.2). No GT and no fitted cutoff.
    """
    from .geometry import iou
    if len(states) != len(observations):
        raise ValueError('Kalman consistency aligns one observation with one track')
    if not states:
        device = observations[0].box.device if observations else 'cpu'
        return torch.empty(0, device=device)
    decoded = torch.stack([item.box.detach() for item in observations])
    predicted = torch.stack([state.kalman_mean[:4].detach() for state in states])
    return iou(decoded, predicted)
