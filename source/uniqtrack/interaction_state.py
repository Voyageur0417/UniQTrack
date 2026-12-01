"""Frozen base-model state for Interaction-only training.

Thresholds in the verdict were fixed before the clean training run.
D1 and D2 writebacks are mechanism ablations, not the paper interaction.

RT-DETR uses Module.training as a control-flow switch, not only for
BatchNorm and Dropout. HybridEncoder rebuilds positional embeddings from
the live feature map only when training is True; the cached buffer is the
640 eval size, while Interaction clips are 480. The decoder likewise runs
all six layers, denoising, and auxiliary losses only on that flag.
Calling encoder.eval() or decoder.eval() during the training forward
therefore changes the original loss, and at 480 it crashes (225 vs 400).

The lock keeps those two flags on the original training branch, and puts
every base BatchNorm and Dropout into eval so running statistics stay
fixed and frozen masks stay off. Interaction remains in train mode.
requires_grad on the detector is not modified.
"""
import hashlib
from torch import nn

WRITEBACKS = ('full', 'track', 'detection')
_FROZEN = (nn.modules.batchnorm._BatchNorm, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)


def _base(name):
    return name != 'interaction' and not name.startswith('interaction.')


def apply_interaction_train_modes(model):
    """Freeze base BatchNorm and Dropout. Leave the RT-DETR training branch on."""
    model.interaction.train()
    for name, module in model.named_modules():
        if _base(name) and isinstance(module, _FROZEN):
            module.eval()


def assert_interaction_train_modes(model):
    if not model.interaction.training:
        raise RuntimeError('Interaction is not in train mode')
    encoder = model.detector.encoder
    decoder = model.detector.decoder
    if not encoder.training:
        raise RuntimeError('Encoder training flag is required for 480 positional embeddings')
    if not decoder.training or not decoder.decoder.training:
        raise RuntimeError('Decoder training flag is required for the original six-layer loss')
    for name, module in model.named_modules():
        if not _base(name):
            continue
        if isinstance(module, _FROZEN) and module.training:
            raise RuntimeError('Base BatchNorm or Dropout is still updating: ' + name)


def buffer_fingerprint(model):
    digest = hashlib.sha256()
    count = 0
    for name, buffer in sorted(model.named_buffers(), key=lambda item: item[0]):
        if name.startswith('interaction.'):
            continue
        digest.update(name.encode())
        digest.update(buffer.detach().cpu().contiguous().numpy().tobytes())
        count += 1
    return {'sha256': digest.hexdigest(), 'buffers': count}


def install_mode_lock(model):
    original = model.forward_frame

    def locked(*args, **kwargs):
        apply_interaction_train_modes(model)
        assert_interaction_train_modes(model)
        return original(*args, **kwargs)

    model.forward_frame = locked
    return original


def materially_better(reference, candidate):
    """Candidate improves recall or track FP, holds TP, and does not worsen adjacent IDs by more than 10%."""
    if candidate['tp'] < 0.98 * reference['tp']:
        return False
    if candidate['adjacent_changed'] > reference['adjacent_changed'] * 1.10 + 2:
        return False
    recall_gain = candidate['recall'] >= reference['recall'] + 0.005
    track_gain = candidate['track_fp'] <= 0.95 * reference['track_fp']
    return bool(recall_gain or track_gain)


def severe_identity_worsening(reference, candidate):
    return candidate['adjacent_changed'] > reference['adjacent_changed'] * 1.25 + 5


def sequence_harmed(reference, candidate):
    if candidate['tp'] < 0.98 * reference['tp']:
        return True
    if candidate['recall'] < reference['recall'] - 0.01:
        return True
    if candidate['track_fp'] > 1.05 * reference['track_fp']:
        return True
    return severe_identity_worsening(reference, candidate)


def clean_verdict(*, loss_decreased, dev_beats_off, locked_harmed, beats_initial, severe_id, train_segments_only):
    if not loss_decreased or not beats_initial or severe_id or train_segments_only or locked_harmed or not dev_beats_off:
        return {
            'verdict': 'H2_NOT_VALIDATED',
            'routing_authorized': False,
            'reliability_authorized': False,
            'suggest_h3': True,
        }
    return {
        'verdict': 'H2_ALL_GAIN_ROUTING_CHECK',
        'routing_authorized': True,
        'reliability_authorized': False,
        'suggest_h3': False,
    }


def direction_effect(detection_iou_d1_vs_d0, track_iou_d2_vs_d0):
    """True when dropping one writeback changes decoder boxes. Fixed before the run."""
    return detection_iou_d1_vs_d0 < 0.995 or track_iou_d2_vs_d0 < 0.995
