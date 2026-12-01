"""Unapproved offline supervision states. Not used by the tracker, matcher, or loss.

Eq.(7) stays in paper_soft_label. A background target of 0 is a separate candidate
branch and is never written into q_id.
"""

STATES = (
    'VALID_MATCH',
    'CONFIRMED_BACKGROUND_CANDIDATE',
    'IDENTITY_UNKNOWN',
    'IGNORE_AMBIGUOUS',
    'WEAK_GEOMETRY_MATCH',
    'ANNOTATION_UNCERTAIN',
    'STRONG_UNMATCHED_GEOMETRY',
)
BACKGROUND_TARGET = 0.


def geometry_state(*, best_person_iou, best_ignore_iou, center_in_ignore,
                   low_visibility_overlap, annotation_gap, metric_tp):
    """Exclusive geometry state. Thresholds are the existing 0 and 0.5 boundaries."""
    if center_in_ignore or best_ignore_iou > 0:
        return 'IGNORE_AMBIGUOUS'
    if annotation_gap or low_visibility_overlap:
        return 'ANNOTATION_UNCERTAIN'
    if metric_tp:
        return 'VALID_MATCH'
    if best_person_iou >= 0.5:
        return 'STRONG_UNMATCHED_GEOMETRY'
    if best_person_iou > 0:
        return 'WEAK_GEOMETRY_MATCH'
    return 'CONFIRMED_BACKGROUND_CANDIDATE'


def supervision_state(geometry, historical_known):
    """Unknown history never becomes q_id=0. It only stays unknown when geometry is not decisive."""
    if geometry == 'CONFIRMED_BACKGROUND_CANDIDATE':
        return geometry
    if not historical_known and geometry == 'VALID_MATCH':
        return 'IDENTITY_UNKNOWN'
    if not historical_known and geometry not in ('IGNORE_AMBIGUOUS', 'ANNOTATION_UNCERTAIN', 'WEAK_GEOMETRY_MATCH', 'STRONG_UNMATCHED_GEOMETRY'):
        return 'IDENTITY_UNKNOWN'
    return geometry


def scheme_c_branch(eq7_valid, state):
    """Eq.(7) wins when it already supervises. Background 0 is only an added branch."""
    if eq7_valid:
        return 'eq7', None
    if state == 'CONFIRMED_BACKGROUND_CANDIDATE':
        return 'background_branch', BACKGROUND_TARGET
    return 'masked', None
