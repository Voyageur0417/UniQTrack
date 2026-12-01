"""Fixed detection-query budget diagnostic. The switch stays unset by default.

K is applied before the six decoder layers. A post-decoder slice of a
500-long head is rejected. Track-query count stays with the legacy lifecycle.
Thresholds below were registered before the H1-R1 measurement and must not be
edited to fit those results.
"""
import inspect
import torch
from .config import CFG
from .diagnostic_budget import CudaInterval, assert_decoder_uses_budget
from .geometry import iou
from .response import allocate

K_GRID = (50, 100, 200, 300, 400, 500)
WARMUP_FRAMES = 10
RECALL_HOLD = 0.01
SPEED_KS = (200, 300)
SPEED_RATIO = 0.75
NO_SPEED_RATIO = 0.90
CRASH_DROP = 0.05
CRASH_K = 400
SCENE_K_GAP = 200
UNUSED_MEDIAN = 200
TRACK_RATE_GAP = 0.05
LOSS_KS = (400, 300, 200, 100, 50)


def install_step_block():
    def blocked(self, *args, **kwargs):
        raise RuntimeError('H1 forbids parameter updates')
    torch.optim.Optimizer.step = blocked


def lower_median(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError('Median requires values')
    return ordered[(len(ordered) - 1) // 2]


def classify_lost_ground_truth(key, presence_frame, source, event):
    """Offline label for a GT matched at K=500 and missed at a lower K."""
    if key in presence_frame['new'] or key in presence_frame['initial']:
        return 'new'
    if event == 'recover' or key in presence_frame['reappeared']:
        return 'recover'
    if source == 'track':
        return 'tracked'
    if source == 'detection':
        return 'detection_held'
    raise ValueError('Lost GT source must be track or detection')


def track_conditioned_gap(active, lost, gt_count):
    """Loss rate of low-active frames minus high-active frames, split at the median."""
    if not (len(active) == len(lost) == len(gt_count)) or not active:
        raise ValueError('Track conditioning needs aligned nonempty frames')
    median = lower_median(active)
    buckets = {'low': [0, 0, 0], 'high': [0, 0, 0]}
    for count, misses, gt in zip(active, lost, gt_count):
        slot = buckets['low' if count < median else 'high']
        slot[0] += misses
        slot[1] += gt
        slot[2] += 1
    report = {
        'median_active': median,
        'low_frames': buckets['low'][2],
        'high_frames': buckets['high'][2],
        'split': buckets['low'][2] > 0 and buckets['high'][2] > 0 and buckets['low'][1] > 0 and buckets['high'][1] > 0,
    }
    if not report['split']:
        report['low_minus_high'] = None
        return report
    report['low_rate'] = buckets['low'][0] / buckets['low'][1]
    report['high_rate'] = buckets['high'][0] / buckets['high'][1]
    report['low_minus_high'] = report['low_rate'] - report['high_rate']
    return report


def _rows(items, checkpoint, **equals):
    found = []
    for item in items:
        if item['checkpoint'] != checkpoint:
            continue
        if all(item[key] == value for key, value in equals.items()):
            found.append(item)
    return found


def _one(items, checkpoint, **equals):
    found = _rows(items, checkpoint, **equals)
    if len(found) != 1:
        raise ValueError(f'Expected one row for {checkpoint} {equals}')
    return found[0]


def _decoder_mean(latency, checkpoint, k):
    found = _rows(latency, checkpoint, k=k)
    if not found:
        raise ValueError(f'Missing decoder latency for {checkpoint} K={k}')
    return sum(item['decoder_ms'] for item in found) / len(found)


def _sequences(quality, checkpoint):
    return sorted({item['sequence'] for item in quality if item['checkpoint'] == checkpoint})


def assess_feasibility(quality, latency, redundancy, track_gaps):
    """Apply the registered A/B/C/D bars. Does not select a production K."""
    checkpoints = sorted({item['checkpoint'] for item in quality})
    if not checkpoints:
        raise ValueError('Feasibility assessment requires measurements')
    ratios = {}
    for checkpoint in checkpoints:
        base = _decoder_mean(latency, checkpoint, 500)
        if base <= 0:
            raise ValueError('Decoder latency must be positive')
        ratios[checkpoint] = {k: _decoder_mean(latency, checkpoint, k) / base for k in SPEED_KS}
        ratios[checkpoint][500] = 1.0
    holds = []
    for checkpoint in checkpoints:
        for k in SPEED_KS:
            if ratios[checkpoint][k] > SPEED_RATIO:
                continue
            for sequence in _sequences(quality, checkpoint):
                base = _one(quality, checkpoint, sequence=sequence, k=500)['recall']
                current = _one(quality, checkpoint, sequence=sequence, k=k)['recall']
                if base - current <= RECALL_HOLD:
                    holds.append({'checkpoint': checkpoint, 'sequence': sequence, 'k': k})
    letter_a = bool(holds) and all(any(item['checkpoint'] == checkpoint for item in holds) for checkpoint in checkpoints)
    letter_d_speed = all(ratios[checkpoint][200] > NO_SPEED_RATIO for checkpoint in checkpoints)
    letter_d_quality = all(
        _one(quality, checkpoint, sequence=sequence, k=500)['recall']
        - _one(quality, checkpoint, sequence=sequence, k=CRASH_K)['recall'] > CRASH_DROP
        for checkpoint in checkpoints for sequence in _sequences(quality, checkpoint))
    holding = {}
    for checkpoint in checkpoints:
        holding[checkpoint] = {}
        for sequence in _sequences(quality, checkpoint):
            base = _one(quality, checkpoint, sequence=sequence, k=500)['recall']
            viable = [item['k'] for item in _rows(quality, checkpoint, sequence=sequence)
                      if base - item['recall'] <= RECALL_HOLD]
            if 500 not in viable:
                raise ValueError('K=500 is the reference and must hold its own recall')
            holding[checkpoint][sequence] = min(viable)
    letter_b = any(max(values.values()) - min(values.values()) >= SCENE_K_GAP for values in holding.values())
    letter_c = False
    for checkpoint in checkpoints:
        unused = [item['unused_median'] for item in redundancy if item['checkpoint'] == checkpoint]
        gaps = [item['low_minus_high'] for item in track_gaps
                if item['checkpoint'] == checkpoint and item['low_minus_high'] is not None]
        if unused and gaps and sum(unused) / len(unused) > UNUSED_MEDIAN and sum(gaps) / len(gaps) >= TRACK_RATE_GAP:
            letter_c = True
    letters = [name for name, flag in (('A', letter_a), ('B', letter_b), ('C', letter_c), ('D', letter_d_speed or letter_d_quality)) if flag]
    return {
        'letters': letters,
        'A': letter_a,
        'B': letter_b,
        'C': letter_c,
        'D': letter_d_speed or letter_d_quality,
        'D_speed': letter_d_speed,
        'D_quality': letter_d_quality,
        'continue_h1_v2': (letter_b or letter_c) and not letter_d_speed and not letter_d_quality,
        'fixed_budget_room': letter_a and not letter_d_speed,
        'paper_claim_supported': False,
        'production_k_adopted': False,
        'holding_k': holding,
        'decoder_ratio_vs_500': ratios,
        'quality_holds': holds,
        'thresholds': {
            'recall_hold': RECALL_HOLD,
            'speed_ks': list(SPEED_KS),
            'speed_ratio': SPEED_RATIO,
            'no_speed_ratio': NO_SPEED_RATIO,
            'crash_drop': CRASH_DROP,
            'crash_k': CRASH_K,
            'scene_k_gap': SCENE_K_GAP,
            'unused_median': UNUSED_MEDIAN,
            'track_rate_gap': TRACK_RATE_GAP,
        },
    }


def percentiles(values):
    import numpy as np
    array = np.asarray(list(values), dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError('Latency sample is empty or nonfinite')
    return {
        'n': int(array.size),
        'mean': float(array.mean()),
        'p50': float(np.percentile(array, 50)),
        'p90': float(np.percentile(array, 90)),
        'p95': float(np.percentile(array, 95)),
        'std': float(array.std()),
    }


def encoder_score_summary(logits, k):
    score = logits.detach().float().amax(-1).reshape(-1)
    if score.numel() < CFG.kmax:
        raise ValueError('Encoder produced fewer candidates than the locked K maximum')
    ordered = torch.sort(score, descending=True).values
    probability = score.sigmoid()
    return {
        'tokens': int(score.numel()),
        'top1_logit': float(ordered[0]),
        'top50_mean_logit': float(ordered[:50].mean()),
        'top200_mean_logit': float(ordered[:200].mean()),
        'top500_mean_logit': float(ordered[:500].mean()),
        'selected_mean_logit': float(ordered[:k].mean()),
        'marginal_logit': float(ordered[k - 1]),
        'fraction_sigmoid_ge_0_3': float((probability >= 0.3).float().mean()),
        'fraction_sigmoid_ge_0_5': float((probability >= 0.5).float().mean()),
    }


def response_observation(probabilities):
    rho, k = allocate(probabilities)
    flat = probabilities.detach().float().flatten()
    return {
        'rho': float(rho),
        'k': int(k),
        'mean': float(flat.mean()),
        'p50': float(flat.median()),
        'fraction_lt_0_3': float((flat < 0.3).float().mean()),
        'fraction_ge_0_3': float((flat >= 0.3).float().mean()),
        'fraction_ge_0_8': float((flat >= 0.8).float().mean()),
    }


class _Stage:
    def __init__(self):
        self.interval = CudaInterval()
        self.opened = 0
        self.closed = 0

    def open(self):
        self.opened += 1
        if self.opened != 1:
            raise RuntimeError('A timing stage opened more than once')
        self.interval.open()

    def close(self):
        self.closed += 1
        if self.closed != 1:
            raise RuntimeError('A timing stage closed more than once')
        self.interval.close()

    def milliseconds(self):
        if self.opened != 1 or self.closed != 1:
            raise RuntimeError('A timing stage did not run exactly once')
        return self.interval.milliseconds()


def _entry_scene(entry):
    if not entry:
        return {'stable': 0, 'mean_last_conf': None, 'mean_kalman_iou': None}
    stable = sum(state.state == 'active' and state.age >= 3 for state in entry)
    confidence = torch.stack([state.last_conf.detach().float().reshape(-1)[:1] for state in entry]).reshape(-1)
    predicted = torch.stack([state.kalman_mean[:4].detach().float() for state in entry])
    stored = torch.stack([state.stored_box.detach().float() for state in entry])
    return {
        'stable': int(stable),
        'mean_last_conf': float(confidence.mean()),
        'mean_kalman_iou': float(iou(predicted, stored).mean()),
    }


@torch.no_grad()
def fixed_k_infer(model, image, view, k, require_legacy=True):
    """One eval frame at a fixed detection K. Does not read targets or update weights.

    require_legacy stays true so the default call rejects a vectorized lifecycle.
    The optional false value only times an already-selected vectorized finish.
    """
    if 'targets' in inspect.signature(fixed_k_infer).parameters:
        raise RuntimeError('Fixed K inference must not grow a targets parameter')
    if model.training:
        raise RuntimeError('Fixed K diagnostic requires eval()')
    if type(k) is not int or not CFG.kmin <= k <= CFG.kmax:
        raise ValueError('Fixed K must be an integer inside the locked bounds')
    if type(require_legacy) is not bool:
        raise TypeError('require_legacy must be a boolean')
    if image.shape[0] != 1 or image.shape[-2:] != (640, 640):
        raise ValueError('Fixed K diagnostic uses one 640 image')
    if model.diagnostic_fixed_k is not None:
        raise RuntimeError('Fixed K diagnostic starts from an unset detection switch')
    if require_legacy and model.lifecycle_impl != 'legacy':
        raise RuntimeError('Fixed K diagnostic starts from the default legacy switch')
    if model.lifecycle_impl not in ('legacy', 'vectorized'):
        raise RuntimeError('Fixed K diagnostic only times legacy or the existing vectorized finish')
    if model.interaction_policy != 'off' or getattr(model, 'writer_mode', 'off') != 'off':
        raise RuntimeError('Fixed K diagnostic does not enable interaction or the writer')
    transformer = model.detector.decoder
    decoder = transformer.decoder
    stages = {name: _Stage() for name in
              ('backbone', 'encoder', 'selection', 'decoder', 'reid', 'network',
               'lifecycle_begin', 'lifecycle_finish', 'complete')}
    layer_runs = [0]
    score_calls = [0]
    captured = {}
    handles = []

    def backbone_pre(module, args):
        stages['network'].open()
        stages['backbone'].open()

    def backbone_post(module, args, output):
        stages['backbone'].close()
        stages['encoder'].open()

    def encoder_post(module, args, output):
        stages['encoder'].close()
        stages['selection'].open()

    def score_post(module, args, output):
        score_calls[0] += 1
        captured['logits'] = output.detach()

    def decoder_pre(module, args):
        stages['selection'].close()
        stages['decoder'].open()

    def decoder_post(module, args, output):
        stages['decoder'].close()

    def layer_post(module, args, output):
        layer_runs[0] += 1
        captured.setdefault('layer_queries', int(output.shape[1]))
        if int(output.shape[1]) != captured['layer_queries']:
            raise AssertionError('Decoder layers disagree on query length')

    def reid_pre(module, args):
        stages['reid'].open()

    def reid_post(module, args, output):
        stages['reid'].close()
        stages['network'].close()

    handles.append(model.detector.backbone.register_forward_pre_hook(backbone_pre))
    handles.append(model.detector.backbone.register_forward_hook(backbone_post))
    handles.append(model.detector.encoder.register_forward_hook(encoder_post))
    handles.append(transformer.enc_score_head.register_forward_hook(score_post))
    handles.append(decoder.register_forward_pre_hook(decoder_pre))
    handles.append(decoder.register_forward_hook(decoder_post))
    handles.extend(layer.register_forward_hook(layer_post) for layer in decoder.layers)
    handles.append(model.reid.register_forward_pre_hook(reid_pre))
    handles.append(model.reid.register_forward_hook(reid_post))
    begin = model.lifecycle.begin_frame
    finish = model.lifecycle.finish_frame
    from . import lifecycle_selector as lifecycle_selector
    vector_finish = lifecycle_selector.finish_frame_vectorized
    use_vector = model.lifecycle_impl == 'vectorized'

    def begin_wrapped(*args, **kwargs):
        stages['lifecycle_begin'].open()
        try:
            return begin(*args, **kwargs)
        finally:
            stages['lifecycle_begin'].close()

    def finish_wrapped(*args, **kwargs):
        stages['lifecycle_finish'].open()
        try:
            return finish(*args, **kwargs)
        finally:
            stages['lifecycle_finish'].close()

    def vector_wrapped(*args, **kwargs):
        stages['lifecycle_finish'].open()
        try:
            return vector_finish(*args, **kwargs)
        finally:
            stages['lifecycle_finish'].close()

    model.lifecycle.begin_frame = begin_wrapped
    if use_vector:
        lifecycle_selector.finish_frame_vectorized = vector_wrapped
    else:
        model.lifecycle.finish_frame = finish_wrapped
    model.diagnostic_fixed_k = k
    try:
        stages['complete'].open()
        result = model.infer_frame(image, view, bootstrap=False)
        stages['complete'].close()
    finally:
        model.diagnostic_fixed_k = None
        model.lifecycle.begin_frame = begin
        model.lifecycle.finish_frame = finish
        lifecycle_selector.finish_frame_vectorized = vector_finish
        for handle in handles:
            handle.remove()
    if result.stats['diagnostic_fixed_k'] != k or result.stats['detection'] != k or result.stats['bootstrap']:
        raise AssertionError('The frame did not keep the requested detection budget')
    if result.stats['dn'] != 0 or result.stats['layers_executed'] != 6 or layer_runs[0] != 6:
        raise AssertionError('Inference must execute all six decoder layers and no DN queries')
    length = assert_decoder_uses_budget(result.stats)
    head = result.outputs['pred_logits'].shape[1]
    if head != length or result.outputs['pred_boxes'].shape[1] != length or captured['layer_queries'] != length:
        raise AssertionError('Decoder layers and prediction heads did not run on the reduced query tensor')
    if k != 500 and head == 500 and result.stats['retained_tracks'] == 0:
        raise AssertionError('Post-decoder truncation of a 500-query head is not a budget reduction')
    if result.stats['interacted'] != 0 or int(result.correction.sum()) != 0:
        raise AssertionError('Fixed K diagnostic must leave interaction closed')
    if result.stats['writer_mode'] != 'off':
        raise AssertionError('Fixed K diagnostic must leave the writer off')
    if len(result.entry) and not torch.equal(result.reliability, torch.ones_like(result.reliability)):
        raise AssertionError('Fixed K diagnostic must keep bootstrap reliability at one')
    if score_calls[0] != 1:
        raise AssertionError('Encoder score head must run once, before the decoder')
    timings = {f'{name}_ms': stage.milliseconds() for name, stage in stages.items()}
    timings['lifecycle_ms'] = timings['lifecycle_begin_ms'] + timings['lifecycle_finish_ms']
    return {
        'result': result,
        'timings': timings,
        'encoder_scores': encoder_score_summary(captured['logits'], k),
        'head_queries': int(head),
        'scene': _entry_scene(result.entry),
        'layers_observed': layer_runs[0],
    }
