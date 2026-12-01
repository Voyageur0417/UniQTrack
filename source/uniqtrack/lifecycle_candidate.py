"""Faster finish-frame candidate. Production Lifecycle.finish_frame stays the default.

Decisions use one batched validity mask and one IoU matrix, then the same
greedy comparisons as geometry.nms. Thresholds, track ids, Kalman and the
accept, recover and expire rules are unchanged.
"""
from dataclasses import replace
import torch
from torch.nn import functional as F
from .config import CFG
from .geometry import iou, valid_boxes
from .track_state import TrackState


def observation_valid(features, boxes, confidence, appearance):
    """Vectorized Observation.valid. One result per row."""
    return (valid_boxes(boxes)
            & torch.isfinite(features).all(-1)
            & torch.isfinite(boxes).all(-1)
            & torch.isfinite(confidence.reshape(-1))
            & torch.isfinite(appearance).all(-1))


def greedy_indices(boxes, scores, keys, threshold):
    """Same order and strict comparison as geometry.nms, without a sync per pair."""
    count = len(scores)
    if count == 0:
        return []
    score_cpu = scores.detach().reshape(-1).float().cpu()
    valid_cpu = (valid_boxes(boxes) & torch.isfinite(scores.reshape(-1))).detach().cpu()
    overlap = iou(boxes.detach()[:, None], boxes.detach()[None]).detach().cpu() if count > 1 else None
    order = sorted(range(count), key=lambda i: (-float(score_cpu[i]), keys[i]))
    kept = []
    for index in order:
        if not bool(valid_cpu[index]):
            continue
        if overlap is None or all(float(overlap[index, other]) <= threshold for other in kept):
            kept.append(index)
    return kept


def select_indices(entry, observations, detections, reliability):
    """Acceptance decisions only. Does not update Kalman, ids or events."""
    low, accepted = set(), set()
    with torch.no_grad():
        if observations:
            track_valid = observation_valid(
                torch.stack([item.feature for item in observations]),
                torch.stack([item.box for item in observations]),
                torch.stack([item.confidence for item in observations]),
                torch.stack([item.appearance for item in observations])).cpu()
            confidence = torch.stack([item.confidence.detach().reshape(()) for item in observations]).cpu()
            candidates = []
            for index, state in enumerate(entry):
                if state.state == 'active' and float(reliability[index]) < CFG.reliability_low:
                    low.add(index)
                elif bool(track_valid[index]) and float(confidence[index]) >= CFG.confidence:
                    candidates.append(index)
            if candidates:
                boxes = torch.stack([observations[index].box for index in candidates])
                scores = torch.stack([observations[index].confidence for index in candidates])
                keys = [entry[index].track_id for index in candidates]
                accepted = {candidates[index] for index in greedy_indices(boxes, scores, keys, CFG.track_nms)}
        emitted_boxes = [observations[index].box for index in sorted(accepted)]
        births = []
        if detections:
            detection_valid = observation_valid(
                torch.stack([item.feature for item in detections]),
                torch.stack([item.box for item in detections]),
                torch.stack([item.confidence for item in detections]),
                torch.stack([item.appearance for item in detections])).cpu()
            detection_confidence = torch.stack(
                [item.confidence.detach().reshape(()) for item in detections]).cpu()
            det_candidates = [index for index in range(len(detections))
                              if bool(detection_valid[index]) and float(detection_confidence[index]) >= CFG.confidence]
            if det_candidates:
                boxes = torch.stack([detections[index].box for index in det_candidates])
                scores = torch.stack([detections[index].confidence for index in det_candidates])
                kept = greedy_indices(boxes, scores, det_candidates, CFG.det_nms)
                if kept and emitted_boxes:
                    birth_boxes = torch.stack([detections[det_candidates[index]].box for index in kept])
                    stored = torch.stack(emitted_boxes)
                    overlap = iou(birth_boxes.detach()[:, None], stored.detach()[None]).detach().cpu()
                    births = [det_candidates[index] for position, index in enumerate(kept)
                              if all(float(overlap[position, other]) <= CFG.det_nms
                                     for other in range(len(emitted_boxes)))]
                else:
                    births = [det_candidates[index] for index in kept]
    return low, accepted, births


def finish_frame_vectorized(lifecycle, observations, detections, reliability):
    """Drop-in for Lifecycle.finish_frame. Caller must pass the live lifecycle."""
    if not lifecycle.pending:
        raise RuntimeError('Missing entry snapshot or duplicate frame commit')
    if len(observations) != len(lifecycle.entry) or len(reliability) != len(lifecycle.entry):
        raise ValueError('Observations and reliability must align with entry snapshot')
    low, accepted, births = select_indices(lifecycle.entry, observations, detections, reliability)
    retained, emitted = [], []
    for index, (state, obs) in enumerate(zip(lifecycle.entry, observations)):
        if index in accepted:
            if lifecycle.writer is None:
                query, appearance = obs.feature, F.normalize(obs.appearance, dim=-1, eps=CFG.eps)
            else:
                from .persistent_writer import quality_descriptors
                descriptors = quality_descriptors(
                    obs.confidence, obs.box, state.kalman_mean[:4], obs.appearance,
                    state.appearance, reliability[index])
                query, appearance, _, _ = lifecycle.writer(
                    obs.feature[None], state.q[None], obs.appearance[None],
                    state.appearance[None], descriptors[None])
                query, appearance = query[0], appearance[0]
            mean, covariance = lifecycle.kalman.update(state.kalman_mean, state.kalman_cov, obs.box)
            updated = replace(state, q=query, appearance=appearance, ref_box=obs.box.detach(),
                              stored_box=obs.box.detach(), last_conf=obs.confidence.detach(),
                              kalman_mean=mean, kalman_cov=covariance, state='active',
                              inactive_count=0, age=state.age + 1)
            lifecycle.events.append(('recover' if state.state == 'inactive' else 'accept', state.track_id))
            emitted.append(updated)
        else:
            count = state.inactive_count + 1
            reason = 'route_low' if index in low else ('retention_failure' if state.state == 'active' else 'inactive')
            lifecycle.events.append((reason, state.track_id))
            if count > CFG.retention:
                lifecycle.events.append(('expire', state.track_id))
                continue
            updated = replace(state, state='inactive', inactive_count=count, age=state.age + 1)
        retained.append(updated)
    for index in births:
        obs = detections[index]
        mean, covariance = lifecycle.kalman.initialize(obs.box)
        state = TrackState(lifecycle.next_id, obs.feature, obs.box.detach(), obs.box.detach(),
                           obs.confidence.detach(), F.normalize(obs.appearance, dim=-1, eps=CFG.eps),
                           1, 0, mean, covariance)
        lifecycle.next_id += 1
        retained.append(state)
        emitted.append(state)
        lifecycle.events.append(('birth', state.track_id))
    lifecycle.tracks = retained
    lifecycle.pending = False
    lifecycle.entry = []
    return emitted


def predict_batched(kalman, means, covariances):
    """Same transition as Kalman.predict, one GEMM for every track."""
    if len(means) == 0:
        return means, covariances
    _, transition, _, process_noise, _ = kalman.matrices(means)
    detached_means = means.detach()
    detached_cov = covariances.detach()
    predicted_means = (transition @ detached_means.transpose(0, 1)).transpose(0, 1)
    predicted_cov = transition @ detached_cov @ transition.transpose(0, 1) + process_noise
    return predicted_means, predicted_cov


def begin_frame_batched(lifecycle):
    """Candidate only. Production Lifecycle.begin_frame is unchanged."""
    if lifecycle.pending:
        raise RuntimeError('A frame may be opened/committed only once')
    lifecycle.frame += 1
    entry, lifecycle.events = [], []
    eligible = []
    for state in lifecycle.tracks:
        if not state.valid():
            lifecycle.events.append(('invalid_delete', state.track_id))
            continue
        eligible.append(state)
    if eligible:
        predicted_means, predicted_covs = predict_batched(
            lifecycle.kalman,
            torch.stack([state.kalman_mean for state in eligible]),
            torch.stack([state.kalman_cov for state in eligible]))
    for index, state in enumerate(eligible):
        predicted = replace(state, kalman_mean=predicted_means[index], kalman_cov=predicted_covs[index])
        if predicted.valid():
            entry.append(predicted)
        else:
            lifecycle.events.append(('invalid_prior_delete', state.track_id))
    lifecycle.entry = entry
    lifecycle.pending = True
    return tuple(entry)
