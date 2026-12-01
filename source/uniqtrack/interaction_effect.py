"""Frozen definitions for the Interaction ALL failure analysis.

Thresholds below were fixed before the paired audit. They are diagnostic
labels, not an online router and not paper Reliability.
"""
from dataclasses import replace
import torch

IOU_MATCH = 0.5
IOU_DELTA = 0.05
BUDGETS = (0.25, 0.50)
RANDOM_SEEDS = (701, 702, 703, 704, 705)
LOCKED_ROUTING_SEED = 701
AUROC_DEVELOPMENT = 0.70
AUROC_REPLICATION = 0.60
MIN_CLASS_COUNT = 50
CLASS_RATIO = 1.25
LEGAL_FEATURES = (
    'age', 'last_conf', 'active', 'inactive_count', 'kalman_stored_iou',
    'query_delta', 'historical_reid_cosine', 'recently_interrupted', 'stable_recent',
)
LABELS = ('BENEFITED', 'HARMED', 'UNCHANGED', 'AMBIGUOUS')


def benefit_label(iou_off, iou_on, gt_off, gt_on, has_gt):
    """Geometric label for one track query. GT is an offline argument only."""
    if not has_gt or iou_off is None or iou_on is None:
        return 'AMBIGUOUS'
    delta = float(iou_on) - float(iou_off)
    if (float(iou_off) >= IOU_MATCH and float(iou_on) >= IOU_MATCH
            and gt_off != gt_on and abs(delta) < IOU_DELTA):
        return 'AMBIGUOUS'
    if float(iou_off) < IOU_MATCH <= float(iou_on):
        return 'BENEFITED'
    if float(iou_on) < IOU_MATCH <= float(iou_off):
        return 'HARMED'
    if delta >= IOU_DELTA:
        return 'BENEFITED'
    if delta <= -IOU_DELTA:
        return 'HARMED'
    return 'UNCHANGED'


def budget_count(active_count, fraction):
    if fraction not in BUDGETS:
        raise ValueError('Interaction budget is frozen at 25% or 50%')
    if active_count < 0:
        raise ValueError('Active count cannot be negative')
    return int(round(active_count * fraction))


def lowest_confidence_mask(entry, active, fraction):
    """Select the lowest stored confidence. This is not a learned router."""
    flags = active.detach().tolist()
    indices = [i for i, flag in enumerate(flags) if flag]
    chosen = set(sorted(indices, key=lambda i: (float(entry[i].last_conf), int(entry[i].track_id)))[:budget_count(len(indices), fraction)])
    mask = torch.zeros(len(flags), dtype=torch.bool, device=active.device)
    for index in chosen:
        mask[index] = True
    return mask


def random_mask(entry, active, fraction, generator):
    flags = active.detach().tolist()
    indices = [i for i, flag in enumerate(flags) if flag]
    generator.shuffle(indices)
    chosen = set(indices[:budget_count(len(indices), fraction)])
    mask = torch.zeros(len(flags), dtype=torch.bool, device=active.device)
    for index in chosen:
        mask[index] = True
    return mask


def clone_track(state):
    fields = {key: value.detach().clone() for key, value in vars(state).items() if isinstance(value, torch.Tensor)}
    return replace(state, **fields)


def snapshot_lifecycle(lifecycle):
    if lifecycle.pending:
        raise RuntimeError('A lifecycle snapshot is only valid between frames')
    return {
        'tracks': tuple(clone_track(state) for state in lifecycle.tracks),
        'next_id': int(lifecycle.next_id),
        'frame': int(lifecycle.frame),
    }


def restore_lifecycle(lifecycle, snap):
    if lifecycle.pending:
        raise RuntimeError('Cannot restore a lifecycle inside an open frame')
    lifecycle.tracks = [clone_track(state) for state in snap['tracks']]
    lifecycle.next_id = int(snap['next_id'])
    lifecycle.frame = int(snap['frame'])
    lifecycle.entry = []
    lifecycle.events = []
    lifecycle.pending = False


def legal_feature_vector(state, previous):
    """Features available before this frame's decoder. previous holds earlier frames only."""
    kalman_iou = _pair_iou(state.kalman_mean[:4], state.stored_box)
    query_delta = None if previous is None else float((state.q.detach().cpu() - previous['q']).float().norm())
    reid_cosine = None if previous is None else _cosine(state.appearance.detach().cpu(), previous['appearance'])
    active = 1.0 if state.state == 'active' else 0.0
    return {
        'age': float(state.age),
        'last_conf': float(state.last_conf),
        'active': active,
        'inactive_count': float(state.inactive_count),
        'kalman_stored_iou': kalman_iou,
        'query_delta': query_delta,
        'historical_reid_cosine': reid_cosine,
        'recently_interrupted': 1.0 if state.inactive_count > 0 else 0.0,
        'stable_recent': 1.0 if state.age >= 3 and state.inactive_count == 0 else 0.0,
    }


def feature_separation(rows):
    """Single-feature AUROC of BENEFITED against HARMED. Other labels are unused."""
    import numpy as np
    from .score_diagnostic import auroc
    report = {}
    kept = [row for row in rows if row['label'] in ('BENEFITED', 'HARMED')]
    for name in LEGAL_FEATURES:
        usable = [row for row in kept if row['features'][name] is not None]
        if len(usable) < 2:
            report[name] = {'n': len(usable), 'auroc': None, 'strength': None, 'benefited_minus_harmed': None}
            continue
        scores = [float(row['features'][name]) for row in usable]
        labels = [1 if row['label'] == 'BENEFITED' else 0 for row in usable]
        score = auroc(labels, scores)
        benefited = [value for value, label in zip(scores, labels) if label == 1]
        harmed = [value for value, label in zip(scores, labels) if label == 0]
        gap = None if not benefited or not harmed else float(np.mean(benefited) - np.mean(harmed))
        report[name] = {
            'n': len(usable),
            'auroc': score,
            'strength': None if score is None else max(float(score), 1.0 - float(score)),
            'benefited_minus_harmed': gap,
        }
    return report


def same_direction(development, replication):
    if development['strength'] is None or replication['strength'] is None:
        return False
    if development['strength'] < AUROC_DEVELOPMENT or replication['strength'] < AUROC_REPLICATION:
        return False
    left = development['benefited_minus_harmed']
    right = replication['benefited_minus_harmed']
    if left is None or right is None or left == 0 or right == 0:
        return False
    return (left > 0) == (right > 0)


def training_segments_gained(before_after_pairs):
    """Both training sequences must improve TP, recall, track FP, and birth continuation."""
    def gained(before, after):
        return (after['tp'] >= before['tp'] and after['recall'] >= before['recall']
                and after['track_fp'] < before['track_fp']
                and after['birth_continuation_fp'] <= before['birth_continuation_fp'])
    return all(gained(before, after) for before, after in before_after_pairs)


def routing_improves(off, candidate, interacted_all):
    if candidate['tp'] < 0.98 * off['tp'] or candidate['recall'] < off['recall'] - 0.01:
        return False
    if candidate['track_fp'] > 1.05 * off['track_fp']:
        return False
    beats_off = candidate['track_fp'] <= 0.95 * off['track_fp'] and candidate['tp'] >= 0.98 * off['tp']
    beats_all = candidate['recall'] >= interacted_all['recall'] + 0.01 and candidate['tp'] >= 0.98 * interacted_all['tp']
    return bool(beats_off or beats_all)


def classify_situation(*, benefited, harmed, predictable, routing_helped, age_shift, train_gain, online_failed):
    if predictable and benefited >= MIN_CLASS_COUNT and benefited >= CLASS_RATIO * max(harmed, 1):
        return 'A_benefited_subset_predictable'
    if benefited >= MIN_CLASS_COUNT and harmed >= MIN_CLASS_COUNT and not predictable:
        return 'B_effects_exist_features_do_not_separate'
    if harmed >= CLASS_RATIO * max(benefited, 1) and harmed >= MIN_CLASS_COUNT and not routing_helped:
        return 'C_mostly_harmful_routing_does_not_rescue'
    if age_shift and train_gain and online_failed:
        return 'D_short_history_training_shift'
    if harmed >= MIN_CLASS_COUNT and not routing_helped:
        return 'C_mostly_harmful_routing_does_not_rescue'
    return 'B_effects_exist_features_do_not_separate'


def _pair_iou(left, right):
    from .geometry import iou
    value = iou(left.detach().float().view(1, 4), right.detach().float().view(1, 4))
    return float(value.reshape(-1)[0])


def _cosine(left, right):
    return float(torch.nn.functional.cosine_similarity(
        left.detach().float().reshape(1, -1), right.detach().float().reshape(1, -1)).reshape(-1)[0])
