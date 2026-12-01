"""Offline GT oracle cases. Not imported by the tracker, matcher, or loss.

Every result that uses these cases is OFFLINE_GT_ORACLE_NOT_DEPLOYABLE.
"""

LABEL = 'OFFLINE_GT_ORACLE_NOT_DEPLOYABLE'
STRICT_REJECT = frozenset({'reject_strict'})
METRIC_REJECT = frozenset({'reject_strict', 'unmatched_overlap'})


def observation_case(*, matched, best_person_iou, best_ignore_iou, center_in_ignore,
                    low_visibility, annotation_gap):
    """Current-frame GT case. Ambiguous observations are not rejectable."""
    if matched:
        return 'keep'
    if center_in_ignore or best_ignore_iou > 0 or low_visibility or annotation_gap:
        return 'ambiguous'
    if best_person_iou == 0:
        return 'reject_strict'
    return 'unmatched_overlap'


def paper_bucket(valid, q_id, q_loc):
    """Reporting buckets for formula (7). They do not change the formula."""
    if not valid:
        return 'uncertain'
    if q_id == 1 and q_loc >= 0.5:
        return 'positive'
    if q_id == 1 and q_loc < 0.5:
        return 'degenerate'
    if q_id == 0 and q_loc == 0:
        return 'negative'
    return 'uncertain'


def anchored_bucket(valid, q_id, q_loc, geometry, history_known):
    """Formula (7) plus the candidate mask. Weak, ignore and unknown stay uncertain."""
    blocked = {
        'IGNORE_AMBIGUOUS', 'WEAK_GEOMETRY_MATCH', 'ANNOTATION_UNCERTAIN',
        'STRONG_UNMATCHED_GEOMETRY', 'IDENTITY_UNKNOWN',
    }
    if not valid or not history_known or geometry in blocked:
        return 'uncertain'
    if geometry == 'VALID_MATCH' and q_id == 1 and q_loc >= 0.5:
        return 'positive'
    if geometry == 'CONFIRMED_BACKGROUND_CANDIDATE' and q_id == 0 and q_loc == 0:
        return 'negative'
    if q_id == 1 and q_loc < 0.5:
        return 'degenerate'
    return 'uncertain'
