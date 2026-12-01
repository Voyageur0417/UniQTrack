"""Offline labels for boxes the tracker actually emitted.

GT is used only while building these labels. Nothing here is an online input,
formula (7), or a training target. The three axes stay separate: whether the
output is a valid emission, whether the box covers a person, and whether the
track identity is the same person.
"""

LABEL = 'OFFLINE_EMITTED_VALIDITY_NOT_AN_ONLINE_INPUT'
PRIMARY = (
    'UNIQUE_CORRECT_OUTPUT',
    'DUPLICATE_OUTPUT',
    'CONFIRMED_INVALID_OUTPUT',
    'IDENTITY_CONFLICT',
    'IGNORE_OR_OCCLUSION',
    'UNCERTAIN',
)
# A training recommendation needs this many distinct track ids, not frames.
MIN_POSITIVE_TRACKS = 20
MIN_NEGATIVE_TRACKS = 20


def classify_emission(*, metric_match, overlaps_owned_gt, history_key, matched_key,
                      second_person_iou, visibility, visibility_valid, case):
    """One primary category plus three axes. Unknown history is not a conflict."""
    if case == 'keep' and not metric_match:
        raise ValueError('A keep case requires a metric match')
    covers = _covers(metric_match, case)
    identity = _identity(metric_match, history_key, matched_key)
    output_valid = _output_valid(metric_match, overlaps_owned_gt, second_person_iou,
                                 visibility, visibility_valid, case, identity)
    primary = _primary(overlaps_owned_gt, identity, case, output_valid)
    if primary not in PRIMARY:
        raise AssertionError('Primary label escaped the declared categories')
    return {
        'primary': primary,
        'covers_person': covers,
        'identity': identity,
        'output_valid': output_valid,
    }


def _covers(metric_match, case):
    if metric_match:
        return 'YES'
    if case == 'reject_strict':
        return 'NO'
    if case == 'ambiguous':
        return 'IGNORE_OR_WEAK'
    if case == 'unmatched_overlap':
        return 'WEAK'
    raise ValueError('Unknown offline case')


def _identity(metric_match, history_key, matched_key):
    if not metric_match or matched_key is None:
        return 'NOT_APPLICABLE'
    if history_key is None:
        return 'UNKNOWN_HISTORY'
    if history_key == matched_key:
        return 'CORRECT'
    return 'CONFLICT'


def _output_valid(metric_match, overlaps_owned_gt, second_person_iou, visibility,
                  visibility_valid, case, identity):
    if overlaps_owned_gt:
        return 'DUPLICATE'
    if case == 'reject_strict':
        return 'INVALID'
    clean = (metric_match and identity in ('CORRECT', 'UNKNOWN_HISTORY')
             and second_person_iou < 0.5 and visibility_valid and float(visibility) == 1.)
    if clean:
        return 'VALID'
    return 'UNCERTAIN'


def _primary(overlaps_owned_gt, identity, case, output_valid):
    if identity == 'CONFLICT':
        return 'IDENTITY_CONFLICT'
    if overlaps_owned_gt or output_valid == 'DUPLICATE':
        return 'DUPLICATE_OUTPUT'
    if case == 'ambiguous':
        return 'IGNORE_OR_OCCLUSION'
    if output_valid == 'VALID' and identity == 'CORRECT':
        return 'UNIQUE_CORRECT_OUTPUT'
    if case == 'reject_strict':
        return 'CONFIRMED_INVALID_OUTPUT'
    return 'UNCERTAIN'


def summarize_emitted(rows):
    """rows contain sequence, track_id and classify_emission() output."""
    frames = {name: 0 for name in PRIMARY}
    axes = {'covers_person': {}, 'identity': {}, 'output_valid': {}}
    tracks = {}
    sequences = {}
    for row in rows:
        frames[row['primary']] += 1
        for axis in axes:
            axes[axis][row[axis]] = axes[axis].get(row[axis], 0) + 1
        key = (row['sequence'], row['track_id'])
        bucket = tracks.setdefault(key, {name: 0 for name in PRIMARY})
        bucket[row['primary']] += 1
        sequences.setdefault(row['sequence'], {name: 0 for name in PRIMARY})
        sequences[row['sequence']][row['primary']] += 1
    positive = negative = duplicate = conflict = 0
    for counts in tracks.values():
        bad = counts['DUPLICATE_OUTPUT'] + counts['CONFIRMED_INVALID_OUTPUT'] + counts['IDENTITY_CONFLICT']
        if counts['UNIQUE_CORRECT_OUTPUT'] > 0 and bad == 0:
            positive += 1
        elif counts['CONFIRMED_INVALID_OUTPUT'] > 0 and counts['UNIQUE_CORRECT_OUTPUT'] == 0 and counts['DUPLICATE_OUTPUT'] == 0:
            negative += 1
        elif counts['DUPLICATE_OUTPUT'] > 0 and counts['UNIQUE_CORRECT_OUTPUT'] == 0:
            duplicate += 1
        elif counts['IDENTITY_CONFLICT'] > 0:
            conflict += 1
    return {
        'frames': frames,
        'frame_total': len(rows),
        'axes_frames': axes,
        'tracks': len(tracks),
        'positive_tracks': positive,
        'confirmed_invalid_tracks': negative,
        'duplicate_tracks': duplicate,
        'identity_conflict_tracks': conflict,
        'sequences': sequences,
        'positives_sufficient': positive >= MIN_POSITIVE_TRACKS,
        'negatives_sufficient': negative >= MIN_NEGATIVE_TRACKS,
        'sample_unit': 'unique_track_id_per_sequence',
        'minimum_tracks': {'positive': MIN_POSITIVE_TRACKS, 'negative': MIN_NEGATIVE_TRACKS},
    }
