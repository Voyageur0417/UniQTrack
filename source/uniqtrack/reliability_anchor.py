"""Unapproved offline candidate. Not used by the tracker, matcher, cache, or loss.

Delayed identity is a supervision-side key for frames after an unambiguous
association. It is never written into q_id, never applied on the establishing
frame, and never injected into online track state.
"""

INITIAL = (None, False)


def strict_anchor_key(*, metric_tp, matched_key, visibility, visibility_valid,
                      best_ignore_iou, center_in_ignore, second_person_iou):
    """Existing 0 and 0.5 boundaries only. A weak overlap cannot create an anchor."""
    if not metric_tp or matched_key is None:
        return None
    if not visibility_valid or float(visibility) != 1.:
        return None
    if center_in_ignore or best_ignore_iou > 0:
        return None
    if second_person_iou >= 0.5:
        return None
    return matched_key


def frame_history_and_next(anchor, strict_key):
    """History visible to this frame was fixed before this frame.

    The strict key observed now can only become history for a later frame.
    A later strict key that disagrees freezes the anchor and masks the future.
    """
    key, conflict = anchor
    history = None if conflict or key is None else key
    if conflict or strict_key is None:
        return history, anchor
    if key is None:
        return history, (strict_key, False)
    if key != strict_key:
        return history, (key, True)
    return history, anchor
