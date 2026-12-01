"""Metric-aligned track-output quality. Offline labels only.

A positive label is an evaluator true positive. A negative label is an evaluator
false positive, including weak overlap and duplicate outputs. Negatives are not
background. Evaluator ignore and a confirmed annotation gap are masked.
Identity conflict stays positive and is not a trained identity head.
"""
from collections import defaultdict
import numpy as np
import torch
from torch import nn

from .geometry import iou
from .lifecycle import Observation

TASK = 'MetricAlignedTrackQuality'
MIN_NEGATIVE_TRACKS = 20
MIN_POSITIVE_TRACKS = 20
MAX_FRAMES_PER_TRACK = 8
MAX_STEPS = 200
TP_RETENTION_FLOOR = 0.98
FEATURE_TIME = 'current_decoder_and_begin_frame_entry'

DECODER = 256
REID = 256
SLICES = {
    'decoder': (0, 256),
    'confidence': (256, 257),
    'box': (257, 261),
    'kalman_box': (261, 265),
    'kalman_iou': (265, 266),
    'current_reid': (266, 522),
    'history_reid': (522, 778),
    'history_query': (778, 1034),
    'age': (1034, 1035),
    'history_available': (1035, 1036),
}
FEATURE_DIM = 1036
KALMAN_COLUMNS = (SLICES['confidence'][0], SLICES['kalman_iou'][0])


def metric_quality_label(evaluator, annotation_gap):
    """Map one evaluator identity to a supervision decision.

    IoU, visibility, duplicate ownership and identity conflict do not appear
    here. Those facts stay beside the label. The evaluator call is the label.
    """
    if evaluator not in ('tp', 'fp', 'ignore'):
        raise ValueError('Evaluator identity must be tp, fp or ignore')
    if evaluator == 'ignore':
        return {'supervision': 'mask', 'label': None, 'mask_reason': 'evaluator_ignore'}
    if annotation_gap:
        return {'supervision': 'mask', 'label': None, 'mask_reason': 'annotation_gap'}
    if evaluator == 'tp':
        return {'supervision': 'positive', 'label': 1, 'mask_reason': None}
    return {'supervision': 'negative', 'label': 0, 'mask_reason': None}


def gap_evidence(raw_id_frames, frame, box, previous_boxes):
    """Same rule as the existing annotation-hole check, with the ids attached.

    frame+1 GT is an offline label fact. It is not a feature.
    """
    current = raw_id_frames.get(frame, set())
    previous = raw_id_frames.get(frame - 1, set())
    following = raw_id_frames.get(frame + 1, set())
    missing = sorted((previous & following) - current)
    stored = previous_boxes.get(frame - 1, {})
    hits = []
    for raw_id in missing:
        if raw_id not in stored:
            continue
        value = float(iou(box[None], stored[raw_id][None]))
        if value >= 0.5:
            hits.append({'raw_id': int(raw_id), 'iou_with_previous_box': value})
    return {
        'applies': bool(hits),
        'missing_neighbor_ids': [int(item) for item in missing],
        'supporting_hits': hits,
        'uses_future_frame_gt': True,
        'used_as_feature': False,
    }


def pack_features(decoder, confidence, box, kalman_box, current_reid, history_reid,
                  history_query, age, history_available):
    """One track-query decision vector. No ground-truth argument exists."""
    if int(history_available) not in (0, 1):
        raise ValueError('History availability is a 0/1 mask')
    flag = float(history_available)
    decoder = _flat(decoder, DECODER)
    current_reid = _flat(current_reid, REID)
    history_reid = _flat(history_reid, REID) * flag
    history_query = _flat(history_query, DECODER) * flag
    box = _flat(box, 4)
    kalman_box = _flat(kalman_box, 4)
    overlap = iou(box[None], kalman_box[None]).reshape(1)
    pieces = [
        decoder, confidence.detach().reshape(1).float().cpu(), box, kalman_box, overlap,
        current_reid, history_reid, history_query,
        torch.tensor([float(np.log1p(age))], dtype=torch.float32),
        torch.tensor([flag], dtype=torch.float32),
    ]
    vector = torch.cat(pieces)
    if vector.shape != (FEATURE_DIM,) or vector.requires_grad or not torch.isfinite(vector).all():
        raise RuntimeError('Quality feature is not a finite detached decision vector')
    return vector


def _flat(value, width):
    tensor = value.detach().reshape(-1).float().cpu()
    if tensor.numel() != width:
        raise ValueError('Feature width does not match the declared slice')
    return tensor


def summarize_tracks(rows):
    """Count frames and track ids. Adjacent frames of one id are one track."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['role'], row['sequence'], row['track_id'])].append(row['label'])
    summary = {
        'minimum_negative_tracks': MIN_NEGATIVE_TRACKS,
        'minimum_positive_tracks': MIN_POSITIVE_TRACKS,
        'sample_unit': 'sequence_track_id',
        'roles': {},
    }
    for role in ('train_pool', 'development', 'locked'):
        role_rows = [row for row in rows if row['role'] == role]
        tracks = {key: value for key, value in groups.items() if key[0] == role}
        positive = {key for key, labels in tracks.items() if 1 in labels}
        negative = {key for key, labels in tracks.items() if 0 in labels}
        lengths = [sum(label in (0, 1) for label in labels) for labels in tracks.values()]
        lengths = [item for item in lengths if item]
        by_sequence = {}
        for sequence in sorted({key[1] for key in tracks}):
            subset = {key: value for key, value in tracks.items() if key[1] == sequence}
            by_sequence[sequence] = _role_counts(subset, [row for row in role_rows if row['sequence'] == sequence])
        summary['roles'][role] = {
            **_role_counts(tracks, role_rows),
            'by_sequence': by_sequence,
            'frames_per_labeled_track': _length_stats(lengths),
            'positive_tracks_sufficient': len(positive) >= MIN_POSITIVE_TRACKS,
            'negative_tracks_sufficient': len(negative) >= MIN_NEGATIVE_TRACKS,
        }
    train = summary['roles']['train_pool']
    development = summary['roles']['development']
    summary['sufficient_for_training'] = bool(
        train['positive_tracks_sufficient'] and train['negative_tracks_sufficient']
        and development['positive_tracks_sufficient'] and development['negative_tracks_sufficient'])
    return summary


def _role_counts(tracks, rows):
    positive = {key for key, labels in tracks.items() if 1 in labels}
    negative = {key for key, labels in tracks.items() if 0 in labels}
    return {
        'positive_frames': sum(row['label'] == 1 for row in rows),
        'negative_frames': sum(row['label'] == 0 for row in rows),
        'masked_frames': sum(row['label'] is None for row in rows),
        'positive_tracks': len(positive),
        'negative_tracks': len(negative),
        'mixed_tracks': len(positive & negative),
        'labeled_tracks': len(positive | negative),
    }


def _length_stats(lengths):
    if not lengths:
        return {'tracks': 0, 'min': None, 'median': None, 'max': None, 'mean': None}
    array = np.asarray(lengths, dtype=float)
    return {'tracks': int(len(array)), 'min': int(array.min()), 'median': float(np.median(array)),
            'max': int(array.max()), 'mean': float(array.mean())}


def assign_fit_split(sequence, track_id):
    """Every frame of one train-pool track stays in one side. Not used on dev or locked."""
    token = '%s:%s' % (sequence, track_id)
    return 'train_fit' if (zlib_crc(token) % 5) else 'train_internal'


def zlib_crc(token):
    import zlib
    return zlib.crc32(token.encode()) & 0xFFFFFFFF


def sample_track_rows(rows, generator, max_frames=MAX_FRAMES_PER_TRACK):
    """Cap one track and keep both labels when the track is mixed."""
    positive = [row for row in rows if row['label'] == 1]
    negative = [row for row in rows if row['label'] == 0]
    if positive and negative:
        half = max_frames // 2
        return _take(positive, half, generator) + _take(negative, max_frames - half, generator)
    labeled = positive or negative
    return _take(labeled, max_frames, generator)


def _take(rows, count, generator):
    if len(rows) <= count:
        return list(rows)
    choice = torch.randperm(len(rows), generator=generator)[:count].tolist()
    return [rows[index] for index in choice]


class Standardizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, values):
        self.mean = values.mean(dim=0)
        self.std = values.std(dim=0).clamp(min=1e-6)
        return self

    def transform(self, values):
        return (values - self.mean) / self.std

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, payload):
        self.mean = payload['mean']
        self.std = payload['std']
        return self


class QualityLinear(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1)

    def forward(self, features):
        return self.score(features).squeeze(-1)


class QualityMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, features):
        return self.score(features).squeeze(-1)


def ranking_metrics(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    return {'auroc': _auroc(scores, labels), 'auprc': _average_precision(scores, labels),
            'ece': _ece(scores, labels), 'positives': int((labels == 1).sum()),
            'negatives': int((labels == 0).sum())}


def _auroc(scores, labels):
    positive = int((labels == 1).sum())
    negative = int((labels == 0).sum())
    if not positive or not negative:
        return None
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and scores[order[stop]] == scores[order[start]]:
            stop += 1
        average = 0.5 * (start + 1 + stop)
        ranks[order[start:stop]] = average
        start = stop
    rank_sum = ranks[labels == 1].sum()
    return float((rank_sum - positive * (positive + 1) / 2) / (positive * negative))


def _average_precision(scores, labels):
    positive = int((labels == 1).sum())
    if not positive or not (labels == 0).any():
        return None
    order = np.argsort(-scores, kind='mergesort')
    hits = np.cumsum(labels[order] == 1)
    precision = hits / np.arange(1, len(order) + 1)
    return float(precision[labels[order] == 1].mean())


def _ece(scores, labels, bins=10):
    scores = np.clip(scores, 0., 1.)
    edges = np.linspace(0., 1., bins + 1)
    total = 0.
    count = len(scores)
    if not count:
        return None
    for left, right in zip(edges[:-1], edges[1:]):
        chosen = (scores >= left) & (scores <= right if right == 1. else scores < right)
        if not chosen.any():
            continue
        total += chosen.mean() * abs(labels[chosen].mean() - scores[chosen].mean())
    return float(total)


def operating_point(scores, labels, floor=TP_RETENTION_FLOOR):
    """Highest threshold on this split that still keeps the requested true positives.

    The caller must pass only the split that is allowed to choose the threshold.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = int((labels == 1).sum())
    if not positives:
        return None
    best = None
    for threshold in np.unique(scores):
        point = _point(scores, labels, float(threshold), positives)
        if point['tp_retention'] + 1e-12 < floor:
            continue
        if best is None or point['fp_kept'] < best['fp_kept'] or (
                point['fp_kept'] == best['fp_kept'] and point['tp_kept'] > best['tp_kept']):
            best = point
    return best


def apply_threshold(scores, labels, threshold):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = int((labels == 1).sum())
    return _point(scores, labels, float(threshold), positives)


def _point(scores, labels, threshold, positives):
    kept = scores >= threshold
    tp_kept = int((kept & (labels == 1)).sum())
    fp_kept = int((kept & (labels == 0)).sum())
    fp_total = int((labels == 0).sum())
    return {
        'threshold': threshold,
        'tp_kept': tp_kept,
        'fp_kept': fp_kept,
        'tp_retention': float(tp_kept / positives),
        'fp_suppression': float(1. - fp_kept / fp_total) if fp_total else None,
        'precision': float(tp_kept / (tp_kept + fp_kept)) if tp_kept + fp_kept else None,
        'recall': float(tp_kept / positives),
    }


def reject_low_quality(observations, entry, scores, threshold, mode):
    """Drop an accept by lowering confidence. The lifecycle state machine stays in place.

    active: only current active tracks. active_recover: active and inactive recover.
    Births are not in this list. Ground truth is not an argument.
    """
    if mode not in ('active', 'active_recover'):
        raise ValueError('Quality gate mode must be active or active_recover')
    if len(observations) != len(entry) or len(scores) != len(entry):
        raise ValueError('Quality scores must align with the entry snapshot')
    revised = []
    for obs, state, score in zip(observations, entry, scores):
        eligible = state.state == 'active' or mode == 'active_recover'
        if eligible and float(score) < threshold:
            revised.append(Observation(obs.feature, obs.box, obs.confidence.detach().reshape(()).new_zeros(()),
                                       obs.appearance))
        else:
            revised.append(obs)
    return revised


def grouped_ranking(track_rows, draws, generator):
    """Resample tracks, then score their frames. Frames are not the resample unit."""
    keys = list(track_rows)
    aucs, aps = [], []
    for _ in range(draws):
        picked = generator.integers(0, len(keys), size=len(keys))
        scores, labels = [], []
        for index in picked:
            for score, label in track_rows[keys[index]]:
                scores.append(score)
                labels.append(label)
        metrics = ranking_metrics(scores, labels)
        if metrics['auroc'] is not None:
            aucs.append(metrics['auroc'])
            aps.append(metrics['auprc'])
    return {'draws': draws, 'valid_draws': len(aucs),
            'auroc_mean': _maybe_mean(aucs), 'auroc_p05': _maybe_quantile(aucs, .05),
            'auroc_p95': _maybe_quantile(aucs, .95),
            'auprc_mean': _maybe_mean(aps), 'auprc_p05': _maybe_quantile(aps, .05),
            'auprc_p95': _maybe_quantile(aps, .95)}


def _maybe_mean(values):
    return None if not values else float(np.mean(values))


def _maybe_quantile(values, quantile):
    return None if not values else float(np.quantile(values, quantile))
