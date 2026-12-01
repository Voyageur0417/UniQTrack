"""Decoder-only scaling rules and top-k comparisons. Production argsort stays in place.

Thresholds are registered before the H1-R1B measurement. A repeatable gap is a
10 percent drop whose five round means do not overlap. Nothing here trains or
replaces foreground_topk.
"""
import torch
from .response import foreground_topk

TRACK_QS = (0, 32, 64, 128)
DET_QS = (50, 100, 200, 300, 500)
ROUNDS = 5
REPEATS = 200
WARMUP = 50
REPEATABLE_DROP = 0.10
NO_DROP = 0.05
FEASIBLE = 'QUERY_SCALING_FEASIBLE'
NOT_FEASIBLE = 'QUERY_SCALING_NOT_FEASIBLE_CURRENT_BACKEND'
INCONCLUSIVE = 'QUERY_SCALING_INCONCLUSIVE'


def _cell(cells, track_q, det_q):
    found = [item for item in cells if item['track_q'] == track_q and item['det_q'] == det_q]
    if len(found) != 1:
        raise ValueError(f'Missing decoder cell track={track_q} det={det_q}')
    return found[0]


def repeatable_drop(cell_low, cell_high, drop=REPEATABLE_DROP):
    if cell_high['cuda_mean'] <= 0:
        raise ValueError('Decoder latency must be positive')
    reduction = (cell_high['cuda_mean'] - cell_low['cuda_mean']) / cell_high['cuda_mean']
    separated = max(cell_low['round_means']) < min(cell_high['round_means'])
    return {
        'reduction': reduction,
        'rounds_separated': separated,
        'repeatable': separated and reduction >= drop,
        'no_measured_drop': reduction < NO_DROP or not separated,
    }


def query_scaling_label(cells, confirmation):
    """Label the current backend from the fixed-track microbenchmark.

    Feasible requires TrackQ=0 on the primary checkpoint and on the confirmation
    checkpoint. A gap that appears only inside the profiler is ignored.
    """
    primary = repeatable_drop(_cell(cells, 0, 200), _cell(cells, 0, 500))
    confirmed = repeatable_drop(_cell(confirmation, 0, 200), _cell(confirmation, 0, 500))
    by_track = {}
    any_gap = primary['repeatable']
    all_flat = primary['no_measured_drop']
    for track_q in sorted({item['track_q'] for item in cells}):
        report = repeatable_drop(_cell(cells, track_q, 200), _cell(cells, track_q, 500))
        by_track[str(track_q)] = report
        any_gap = any_gap or report['repeatable']
        all_flat = all_flat and report['no_measured_drop']
    if primary['repeatable'] and confirmed['repeatable']:
        label = FEASIBLE
    elif all_flat and confirmed['no_measured_drop']:
        label = NOT_FEASIBLE
    else:
        label = INCONCLUSIVE
    return {
        'label': label,
        'continue_h1_research': label == FEASIBLE,
        'start_h1_v2_training': False,
        'paper_claim_supported': False,
        'production_k_adopted': False,
        'engineering_optimization_is_not_h1_gain': True,
        'primary_track0': primary,
        'confirmation_track0': confirmed,
        'by_track': by_track,
        'thresholds': {'repeatable_drop': REPEATABLE_DROP, 'no_drop': NO_DROP, 'rounds': ROUNDS, 'repeats': REPEATS},
    }


def selection_agreement(logits, k):
    """Compare production stable argsort with an experimental torch.topk.

    The experimental indices are not written back into the tracker.
    """
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError('Selection agreement expects one image [1, tokens, classes]')
    stable = foreground_topk(logits, k)[0]
    experimental = torch.topk(logits.max(-1).values, k, dim=-1, largest=True, sorted=True).indices[0]
    return {
        'k': int(k),
        'order_equal': bool(torch.equal(stable, experimental)),
        'set_equal': set(stable.tolist()) == set(experimental.tolist()),
        'first_mismatch': None if torch.equal(stable, experimental) else int((stable != experimental).nonzero()[0]),
    }


def summarize_latency(cuda_ms, wall_ms):
    import numpy as np
    cuda = np.asarray(cuda_ms, dtype=float)
    wall = np.asarray(wall_ms, dtype=float)
    if cuda.size == 0 or not np.isfinite(cuda).all() or not np.isfinite(wall).all():
        raise ValueError('Latency sample is empty or nonfinite')

    def block(values):
        return {
            'n': int(values.size),
            'mean': float(values.mean()),
            'p50': float(np.percentile(values, 50)),
            'p90': float(np.percentile(values, 90)),
            'p95': float(np.percentile(values, 95)),
            'std': float(values.std()),
        }

    cuda_block = block(cuda)
    return {
        'cuda': cuda_block,
        'cpu_wall': block(wall),
        'decoder_only_fps': 1000.0 / cuda_block['mean'],
        'single_launch_latency': True,
        'throughput_not_used': True,
    }
