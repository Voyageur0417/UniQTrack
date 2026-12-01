"""Diagnostic detection-query budgets. infer_frame and S0 bootstrap stay unchanged.

fixed500 and fixed475 ignore the response head. dynamic reads allocate() from
image features only. All three keep bootstrap reliability at 1, skip the writer,
and leave correction empty, so untrained interaction weights are not applied.
"""
import torch
from .config import CFG
from .dynamic_decoder import DynamicDecoder
from .lifecycle import Observation
from .reliability import route
from .response import allocate

MODES = ('fixed500', 'fixed475', 'dynamic')
FIXED_475 = 475


def select_detection_budget(mode, probabilities=None):
    if mode == 'fixed500':
        return None, CFG.kmax
    if mode == 'fixed475':
        if not CFG.kmin <= FIXED_475 <= CFG.kmax:
            raise ValueError('Diagnostic 475 is outside the locked K bounds')
        return None, FIXED_475
    if mode == 'dynamic':
        if probabilities is None:
            raise ValueError('Dynamic K requires response probabilities, not GT')
        return allocate(probabilities)
    raise ValueError('Unknown diagnostic budget')


def assert_decoder_uses_budget(stats):
    """The decoder tensor length is K plus track queries plus inference DN."""
    expected = stats['detection'] + stats['retained_tracks'] + stats['dn']
    if stats['actual_decoder_length'] != expected or stats['processed'] != stats['detection'] + stats['retained_tracks']:
        raise AssertionError('Reported decoder length does not match the query tensor')
    if stats['dn'] != 0:
        raise AssertionError('Diagnostic inference must not append training DN queries')
    return stats['actual_decoder_length']


class CudaInterval:
    """Records a CUDA interval. synchronize() is required before reading it."""

    def __init__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self._closed = False

    def open(self):
        self.start.record()
        return self

    def close(self):
        self.end.record()
        self._closed = True
        return self

    def milliseconds(self):
        if not self._closed:
            raise RuntimeError('CUDA interval is still open')
        torch.cuda.synchronize()
        return float(self.start.elapsed_time(self.end))


@torch.no_grad()
def diagnostic_budget_infer(model, image, view, mode):
    """One frame. Caller owns lifecycle reset. Does not read targets."""
    if model.training:
        raise RuntimeError('Diagnostic budget requires eval()')
    if mode not in MODES:
        raise ValueError('Unknown diagnostic budget')
    if image.shape[0] != 1:
        raise ValueError('Diagnostic budget supports batch 1')
    entry = model.lifecycle.begin_frame()
    device = image.device
    backbone_time, encoder_time, decoder_time, lifecycle_time = (CudaInterval() for _ in range(4))
    backbone_time.open()
    raw = model.detector.backbone(image)
    backbone_time.close()
    encoder_time.open()
    aligned = []
    handles = [module.register_forward_hook(lambda module, args, out: aligned.append(out))
               for module in model.detector.encoder.input_proj]
    try:
        features = model.detector.encoder(raw)
    finally:
        for handle in handles:
            handle.remove()
    tokens = torch.cat([item.flatten(2).transpose(1, 2) for item in aligned], 1)[0]
    encoder_time.close()
    probabilities = model.response(tokens) if mode == 'dynamic' else None
    rho, k = select_detection_budget(mode, probabilities)
    query = torch.stack([state.q for state in entry]) if entry else tokens.new_empty(0, 256)
    reference = torch.stack([state.ref_box for state in entry]) if entry else tokens.new_empty(0, 4)
    reliability = tokens.new_ones(len(entry))
    active = torch.tensor([state.state == 'active' for state in entry], device=device, dtype=torch.bool)
    correction = route(reliability)[1] & active
    if int(correction.sum()) != 0:
        raise RuntimeError('Bootstrap diagnostic budget must not open interaction')
    decoder_time.open()
    output, decoded, stats = DynamicDecoder(model.detector.decoder, model.interaction)(
        features, k, query, view.boxes_to_view(reference), correction)
    decoder_time.close()
    length = assert_decoder_uses_budget(stats)
    if stats['detection'] != k or length != k + len(entry):
        raise AssertionError('Decoder input length is not the requested detection budget plus tracks')
    embeddings = model.reid(decoded)
    boxes = view.boxes_to_original(output['pred_boxes'][0])
    confidence = output['pred_logits'][0, :, 0].sigmoid()
    observations = [Observation(decoded[index], boxes[index], confidence[index], embeddings[index])
                    for index in range(len(decoded))]
    previous_writer = model.lifecycle.writer
    lifecycle_time.open()
    try:
        model.lifecycle.writer = None
        emitted = model.lifecycle.finish_frame(observations[k:], observations[:k], reliability)
    finally:
        model.lifecycle.writer = previous_writer
    lifecycle_time.close()
    source = {state.track_id: k + index for index, state in enumerate(entry)}
    birth_by_feature = {id(item.feature): index for index, item in enumerate(observations[:k])}
    for state in emitted:
        if state.track_id not in source:
            source[state.track_id] = birth_by_feature[id(state.q)]
    timings = {
        'backbone_ms': backbone_time.milliseconds(),
        'encoder_ms': encoder_time.milliseconds(),
        'decoder_ms': decoder_time.milliseconds(),
        'lifecycle_ms': lifecycle_time.milliseconds(),
    }
    timings['model_ms'] = sum(timings.values())
    return {
        'emitted': emitted, 'source': source, 'entry': entry, 'events': list(model.lifecycle.events),
        'boxes': boxes, 'confidence': confidence, 'rho': rho, 'k': k, 'stats': dict(stats),
        'timings': timings, 'correction_count': int(correction.sum()), 'writer_used': False,
        'reliability_module_called': False, 'bootstrap_scores': True,
    }
