"""Diagnostic geometry of the existing IdentityMatcher pairs.

Bins describe IoU. They are not matcher thresholds and they do not change the loss.
"""
from .geometry import iou


def assignment_geometry(result, target, assignment, sidecar):
    k = int(result.stats['detection'])
    pred = result.outputs['pred_boxes'][0].detach()
    boxes = target['boxes'].detach()
    source, destination = assignment
    bins = {'iou_eq_0': 0, 'iou_gt_0_lt_0_3': 0, 'iou_ge_0_3_lt_0_5': 0, 'iou_ge_0_5': 0}
    detection_positives = track_positives = 0
    better = low = history_match = history_mismatch = history_unknown = emitted_low = 0
    emitted = {identity for event, identity in result.stats.get('events', []) if event in ('accept', 'birth')}
    pairs = []
    entry = result.entry
    for query, gt_index in zip(source.tolist(), destination.tolist()):
        overlap = float(iou(pred[query], boxes[gt_index]))
        if query < k:
            detection_positives += 1
            continue
        track_positives += 1
        state = entry[query - k]
        history = sidecar.get(state.track_id)
        key = target['train_keys'][gt_index]
        best = float(iou(pred[:k], boxes[gt_index]).max()) if k else 0.
        higher = best > overlap
        if higher:
            better += 1
        bins[_bucket(overlap)] += 1
        if overlap < 0.5:
            low += 1
        matched = history is not None and _key(history) == _key(key)
        if history is None:
            history_unknown += 1
        elif matched:
            history_match += 1
        else:
            history_mismatch += 1
        was_emitted = state.track_id in emitted
        if overlap < 0.5 and was_emitted:
            emitted_low += 1
        pairs.append({
            'track_id': int(state.track_id),
            'key': _json(_key(key)),
            'history_key': _json(_key(history)),
            'iou': overlap,
            'higher_iou_detection_candidate': higher,
            'history_matches_assigned_key': matched,
            'emitted': was_emitted,
        })
    return {
        'detection_positives': detection_positives,
        'track_positives': track_positives,
        'track_iou_bins': bins,
        'track_assignments_with_higher_iou_detection_candidate': better,
        'low_iou_track_pairs_in_main_assignment': low,
        'low_iou_means_included_in_official_box_loss': True,
        'history_matches_assigned_key': history_match,
        'history_differs_from_assigned_key': history_mismatch,
        'history_unknown': history_unknown,
        'low_iou_and_emitted': emitted_low,
        'pairs': pairs,
        'bins_are_matcher_thresholds': False,
    }


def link_next_frame(records):
    """Within one three-frame clip, compare a track's IoU with the next frame."""
    improved = worsened = flat = missing = low_continuous = 0
    for earlier, later in zip(records, records[1:]):
        nxt = {}
        for pair in (later.get('assignment_geometry') or {}).get('pairs', []):
            nxt[(pair['track_id'], tuple(pair['key']))] = pair['iou']
        for pair in (earlier.get('assignment_geometry') or {}).get('pairs', []):
            if pair['iou'] >= 0.5 or not pair['history_matches_assigned_key']:
                continue
            low_continuous += 1
            found = nxt.get((pair['track_id'], tuple(pair['key'])))
            if found is None:
                missing += 1
                continue
            delta = found - pair['iou']
            if delta > 1e-3:
                improved += 1
            elif delta < -1e-3:
                worsened += 1
            else:
                flat += 1
    return {
        'low_iou_history_continuous_pairs': low_continuous,
        'next_frame_iou_improved': improved,
        'next_frame_iou_worsened': worsened,
        'next_frame_iou_flat': flat,
        'no_next_frame_same_track_and_key': missing,
        'scope': 'within_clip_not_a_new_loss',
    }


def _bucket(overlap):
    if overlap <= 0:
        return 'iou_eq_0'
    if overlap < 0.3:
        return 'iou_gt_0_lt_0_3'
    if overlap < 0.5:
        return 'iou_ge_0_3_lt_0_5'
    return 'iou_ge_0_5'


def _key(value):
    if isinstance(value, (list, tuple)):
        return tuple(_key(item) for item in value)
    return value


def _json(value):
    if isinstance(value, tuple):
        return [_json(item) for item in value]
    return value
