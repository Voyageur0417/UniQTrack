"""Frozen-base protocol for Writer-only H3 training.

The RT-DETR training flag stays on, for the same reason as Interaction training:
at 480 it selects the live positional embedding and the six-layer loss.
Base BatchNorm and Dropout stay in eval. requires_grad on the detector is untouched.
"""
import hashlib
from torch import nn

_FROZEN = (nn.modules.batchnorm._BatchNorm, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)
SUPPRESS_GATE = 0.5


def _base(name):
    return name != 'writer' and not name.startswith('writer.')


def apply_writer_train_modes(model):
    model.writer.train()
    for name, module in model.named_modules():
        if _base(name) and isinstance(module, _FROZEN):
            module.eval()


def assert_writer_train_modes(model):
    if not model.writer.training:
        raise RuntimeError('Writer is not in train mode')
    if model.writer_mode not in ('plain', 'confidence_proxy'):
        raise RuntimeError('Writer training requires plain or confidence_proxy mode')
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
        if name.startswith('writer.'):
            continue
        digest.update(name.encode())
        digest.update(buffer.detach().cpu().contiguous().numpy().tobytes())
        count += 1
    return {'sha256': digest.hexdigest(), 'buffers': count}


def install_writer_lock(model):
    original = model.forward_frame

    def locked(*args, **kwargs):
        apply_writer_train_modes(model)
        assert_writer_train_modes(model)
        return original(*args, **kwargs)

    model.forward_frame = locked
    return original


def materially_better(reference, candidate):
    """Same pre-registered bar as the Interaction round: hold TP, limit adjacent IDs, gain recall or track FP."""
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


def h3_verdict(*, next_frame, cross_frame_grad, loss_decreased, w2_beats_w1, w2_beats_w0,
               severe_id, train_segments_only, gate_differs):
    """Fixed before the run. Quality-aware value requires a gain over the plain writer, not only over OFF."""
    ok = (next_frame and cross_frame_grad and loss_decreased and w2_beats_w1 and w2_beats_w0
          and not severe_id and not train_segments_only and gate_differs)
    if not ok:
        return {'verdict': 'H3_NOT_VALIDATED', 'paper_claim_supported': False}
    return {'verdict': 'H3_QUALITY_GAIN', 'paper_claim_supported': False}
