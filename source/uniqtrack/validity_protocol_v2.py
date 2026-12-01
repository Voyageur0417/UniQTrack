"""Candidate output-validity labels. Not an online input and not a trained target.

The evaluator identity comes only from the existing metric match: a box is a
true positive, a false positive, or ignored because its center lies in an ignore
region. Low visibility is not evaluator-ignore. A metric false positive is not
background. Identity conflict is an association error on a box the evaluator
already accepted, so it is not a suppression target.
"""

LABEL = 'OFFLINE_VALIDITY_PROTOCOL_V2_NOT_AN_ONLINE_INPUT'
CATEGORIES = (
    'VALID_UNIQUE_OUTPUT',
    'DUPLICATE_SUPPRESSIBLE_OUTPUT',
    'IDENTITY_CONFLICT',
    'GEOMETRIC_FALSE_POSITIVE',
    'IGNORE_OR_UNCERTAIN',
)
# Track ids, not adjacent frames. Fixed before the multi-sequence count.
MIN_TRACKS = 20


def classify_v2(*, evaluator, overlaps_owned_gt, history_key, matched_key,
                best_person_iou, low_visibility, annotation_gap):
    """One candidate label. evaluator is tp, fp, or ignore."""
    if evaluator not in ('tp', 'fp', 'ignore'):
        raise ValueError('Evaluator identity must be tp, fp, or ignore')
    identity = _identity(evaluator, history_key, matched_key)
    if evaluator == 'ignore':
        primary = 'IGNORE_OR_UNCERTAIN'
    elif evaluator == 'tp' and identity == 'CONFLICT':
        primary = 'IDENTITY_CONFLICT'
    elif evaluator == 'tp':
        primary = 'VALID_UNIQUE_OUTPUT'
    elif overlaps_owned_gt:
        primary = 'DUPLICATE_SUPPRESSIBLE_OUTPUT'
    elif low_visibility or annotation_gap or 0. < float(best_person_iou) < 0.5:
        primary = 'IGNORE_OR_UNCERTAIN'
    elif float(best_person_iou) == 0. and not annotation_gap:
        primary = 'GEOMETRIC_FALSE_POSITIVE'
    else:
        primary = 'IGNORE_OR_UNCERTAIN'
    if primary not in CATEGORIES:
        raise AssertionError('Protocol v2 label escaped the declared categories')
    return {'primary': primary, 'evaluator': evaluator, 'identity': identity}


def _identity(evaluator, history_key, matched_key):
    if evaluator != 'tp' or matched_key is None:
        return 'NOT_APPLICABLE'
    if history_key is None:
        return 'UNKNOWN_HISTORY'
    if history_key == matched_key:
        return 'CORRECT'
    return 'CONFLICT'


def summarize_v2(rows):
    """One sample is one track id inside one sequence."""
    frames = {name: 0 for name in CATEGORIES}
    tracks = {}
    for row in rows:
        frames[row['primary']] += 1
        key = (row['sequence'], row['track_id'])
        bucket = tracks.setdefault(key, {name: 0 for name in CATEGORIES})
        bucket[row['primary']] += 1
    pure = {name: 0 for name in CATEGORIES}
    mixed = 0
    decisive = (
        'VALID_UNIQUE_OUTPUT', 'DUPLICATE_SUPPRESSIBLE_OUTPUT',
        'IDENTITY_CONFLICT', 'GEOMETRIC_FALSE_POSITIVE',
    )
    for counts in tracks.values():
        present = [name for name in decisive if counts[name] > 0]
        if len(present) == 1:
            pure[present[0]] += 1
        elif not present:
            pure['IGNORE_OR_UNCERTAIN'] += 1
        else:
            mixed += 1
    return {
        'frames': frames,
        'frame_total': len(rows),
        'tracks': len(tracks),
        'pure_tracks': pure,
        'mixed_tracks': mixed,
        'positive_tracks_sufficient': pure['VALID_UNIQUE_OUTPUT'] >= MIN_TRACKS,
        'geometric_tracks_sufficient': pure['GEOMETRIC_FALSE_POSITIVE'] >= MIN_TRACKS,
        'duplicate_tracks_sufficient': pure['DUPLICATE_SUPPRESSIBLE_OUTPUT'] >= MIN_TRACKS,
        'minimum_tracks': MIN_TRACKS,
        'sample_unit': 'unique_track_id_per_sequence',
    }
