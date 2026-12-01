"""Offline labels for a future post-decoder validity score.

These labels are not formula (7), are not fed to the online tracker, and are not
a trained target in this round. Unmatched output is not background. Unknown
history is not a wrong identity. Overlap with a GT already taken by another
query is a duplicate output, not background.
"""
import torch

LABEL = 'OFFLINE_GT_LABEL_NOT_AN_ONLINE_INPUT'
CATEGORIES = (
    'unique_correct',
    'duplicate_output',
    'wrong_identity',
    'clearly_invalid',
    'ambiguous',
)


def validity_label(*, is_unique_match, overlaps_owned_gt, history_key, matched_key,
                   second_person_iou, visibility, visibility_valid, case):
    if overlaps_owned_gt:
        return 'duplicate_output'
    if history_key is not None and matched_key is not None and history_key != matched_key:
        return 'wrong_identity'
    if is_unique_match and second_person_iou >= 0.5:
        return 'ambiguous'
    if (is_unique_match and visibility_valid and float(visibility) == 1.
            and (history_key is None or history_key == matched_key)):
        return 'unique_correct'
    if case == 'reject_strict':
        return 'clearly_invalid'
    return 'ambiguous'


def summarize_validity(rows):
    """rows are {'track_id', 'label'} from one segment. No class is invented."""
    frames = {name: 0 for name in CATEGORIES}
    tracks = {}
    for row in rows:
        frames[row['label']] += 1
        tracks.setdefault(row['track_id'], {name: 0 for name in CATEGORIES})
        tracks[row['track_id']][row['label']] += 1
    positive_tracks = negative_tracks = duplicate_tracks = mixed_tracks = 0
    for counts in tracks.values():
        clean = counts['unique_correct'] > 0 and all(
            counts[name] == 0 for name in ('duplicate_output', 'wrong_identity', 'clearly_invalid'))
        negative = counts['clearly_invalid'] > 0 and counts['unique_correct'] == 0
        if clean:
            positive_tracks += 1
        elif negative:
            negative_tracks += 1
        elif counts['duplicate_output'] > 0:
            duplicate_tracks += 1
        else:
            mixed_tracks += 1
    credible_negative_frames = frames['clearly_invalid']
    return {
        'frames': frames,
        'frame_total': len(rows),
        'tracks': len(tracks),
        'positive_tracks': positive_tracks,
        'clearly_invalid_tracks': negative_tracks,
        'duplicate_tracks': duplicate_tracks,
        'other_tracks': mixed_tracks,
        'credible_positive_frames': frames['unique_correct'],
        'credible_negative_frames': credible_negative_frames,
        'negatives_sufficient': credible_negative_frames >= 50 and negative_tracks >= 20,
    }


def pre_decoder_reliability_inputs(states):
    """History used by the existing reliability predictor and correction route.

    The tensors are the previous accepted query, last confidence, age, the
    current Kalman box, and the stored box. The current decoder output is absent.
    """
    if not states:
        empty = torch.empty(0)
        return {'query': empty, 'last_conf': empty, 'age': empty,
                'kalman_box': empty, 'stored_box': empty}
    return {
        'query': torch.stack([state.q.detach() for state in states]),
        'last_conf': torch.stack([state.last_conf.detach() for state in states]),
        'age': torch.tensor([state.age for state in states]),
        'kalman_box': torch.stack([state.kalman_mean[:4].detach() for state in states]),
        'stored_box': torch.stack([state.stored_box.detach() for state in states]),
    }


def post_decoder_online_inputs(states, observations):
    """Information available after the decoder and before accept. No GT field."""
    from .geometry import iou
    if len(states) != len(observations):
        raise ValueError('Post-decoder inputs align one observation with one track')
    if not states:
        empty = torch.empty(0)
        return {'decoder_feature': empty, 'confidence': empty, 'predicted_box': empty,
                'kalman_box': empty, 'kalman_consistency': empty, 'historical_query': empty,
                'reid_embedding': empty, 'historical_reid': empty}
    decoded = torch.stack([item.box.detach() for item in observations])
    kalman = torch.stack([state.kalman_mean[:4].detach() for state in states])
    return {
        'decoder_feature': torch.stack([item.feature.detach() for item in observations]),
        'confidence': torch.stack([item.confidence.detach() for item in observations]),
        'predicted_box': decoded,
        'kalman_box': kalman,
        'kalman_consistency': iou(decoded, kalman),
        'historical_query': torch.stack([state.q.detach() for state in states]),
        'reid_embedding': torch.stack([item.appearance.detach() for item in observations]),
        'historical_reid': torch.stack([state.appearance.detach() for state in states]),
    }
