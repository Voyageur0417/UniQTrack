"""Replay of the production output chain. Not a second tracker.

Order follows Lifecycle.finish_frame: track confidence and track NMS happen
before detection NMS and birth suppression. GT is not an input.
"""
import torch
from .config import CFG
from .geometry import iou, nms, valid_boxes


def _ok(box, confidence):
    return bool(valid_boxes(box)) and bool(torch.isfinite(confidence))


def replay_emission_indices(track_boxes, track_confidence, track_ids, track_active,
                            detection_boxes, detection_confidence, reliability):
    """Return the indices production would accept. Does not touch Lifecycle."""
    if not (len(track_boxes) == len(track_confidence) == len(track_ids) == len(track_active) == len(reliability)):
        raise ValueError('Track tensors must describe the same entry snapshot')
    low, candidates = set(), []
    for index in range(len(track_boxes)):
        if track_active[index] and float(reliability[index]) < CFG.reliability_low:
            low.add(index)
        elif _ok(track_boxes[index], track_confidence[index]) and float(track_confidence[index]) >= CFG.confidence:
            candidates.append(index)
    if candidates:
        kept = nms(track_boxes[candidates], track_confidence[candidates],
                   [track_ids[index] for index in candidates], CFG.track_nms)
        accepted = {candidates[index] for index in kept}
    else:
        accepted = set()
    accepted_boxes = track_boxes[sorted(accepted)] if accepted else track_boxes.new_zeros((0, 4))
    det_candidates = [index for index in range(len(detection_boxes))
                      if _ok(detection_boxes[index], detection_confidence[index])
                      and float(detection_confidence[index]) >= CFG.confidence]
    if det_candidates:
        det_kept = nms(detection_boxes[det_candidates], detection_confidence[det_candidates],
                       det_candidates, CFG.det_nms)
        births = []
        for index in det_kept:
            source = det_candidates[index]
            blocked = any(float(iou(detection_boxes[source], box)) > CFG.det_nms for box in accepted_boxes)
            if not blocked:
                births.append(source)
    else:
        births = []
    removed_by_nms = set(candidates) - accepted
    suppressed = []
    if det_candidates:
        for index in det_kept:
            source = det_candidates[index]
            if source not in births:
                suppressed.append(source)
    return {
        'track_low': low,
        'track_confidence': set(candidates),
        'track_nms': accepted,
        'track_nms_removed': removed_by_nms,
        'detection_confidence': set(det_candidates),
        'detection_births': births,
        'detection_suppressed': suppressed,
    }


def pair_count(boxes, lower, upper=None):
    """Unordered pairs whose IoU is >= lower and, if given, <= upper."""
    count = len(boxes)
    if count < 2:
        return 0
    overlap = iou(boxes.detach().cpu()[:, None], boxes.detach().cpu()[None])
    found = 0
    for left in range(count):
        for right in range(left + 1, count):
            value = float(overlap[left, right])
            if value < lower:
                continue
            if upper is not None and value > upper:
                continue
            found += 1
    return found


def nms_resolved_pairs(boxes, confidence, ids, active, reliability):
    """Pairs above the existing track-NMS cutoff that confidence let through and NMS split."""
    stages = replay_emission_indices(
        boxes, confidence, ids, active, boxes.new_zeros((0, 4)), confidence.new_zeros(0), reliability)
    pool = sorted(stages['track_confidence'])
    if len(pool) < 2:
        return 0
    overlap = iou(boxes.detach().cpu()[:, None], boxes.detach().cpu()[None])
    resolved = 0
    kept = stages['track_nms']
    for left_i, left in enumerate(pool):
        for right in pool[left_i + 1:]:
            if float(overlap[left, right]) <= CFG.track_nms:
                continue
            if (left in kept) != (right in kept):
                resolved += 1
    return resolved
