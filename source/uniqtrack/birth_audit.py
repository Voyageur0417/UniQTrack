"""Read-only replay of actual lifecycle birth decisions; no GT and no thresholds changed."""
import torch
from .config import CFG
from .geometry import valid_boxes, nms, iou, xyxy


@torch.no_grad()
def audit_birth(result):
    k = result.stats['detection']
    boxes = result.original_outputs['pred_boxes'][0]
    confidence = result.original_outputs['pred_logits'][0, :, 0].sigmoid()
    valid = valid_boxes(boxes) & torch.isfinite(result.features).all(-1) & torch.isfinite(result.embeddings).all(-1)
    valid &= torch.isfinite(confidence)
    tracks = [i for i, state in enumerate(result.entry)
              if not (state.state == 'active' and float(result.reliability[i]) < CFG.reliability_low)
              and bool(valid[k+i]) and float(confidence[k+i]) >= CFG.confidence]
    accepted = [tracks[j] for j in nms(boxes[[k+i for i in tracks]], confidence[[k+i for i in tracks]],
                                      [result.entry[i].track_id for i in tracks], CFG.track_nms)] if tracks else []
    candidates = [q for q in range(k) if bool(valid[q]) and float(confidence[q]) >= CFG.confidence]
    kept = [candidates[i] for i in nms(boxes[candidates], confidence[candidates], candidates, CFG.det_nms)] if candidates else []
    suppressed = [q for q in kept if any(float(iou(boxes[q], boxes[k+i])) > CFG.det_nms for i in accepted)]
    expected = [q for q in kept if q not in suppressed]
    births = [event[1] for event in result.stats['events'] if event[0] == 'birth']
    actual = [result.source_queries[t] for t in births]
    assert expected == actual, (expected, actual)
    assert {result.entry[i].track_id for i in accepted} == {e[1] for e in result.stats['events'] if e[0] in ('accept', 'recover')}
    p = confidence[:k].float()
    edges = xyxy(boxes[:k])
    track_p = confidence[k:].float()
    return {'detection_queries': k, 'retained_track_queries_before': len(result.entry),
            'decoder_input_length': result.stats['actual_decoder_length'],
            'confidence_min_median_p90_p99_max': torch.quantile(p, p.new_tensor([0., .5, .9, .99, 1.])).tolist(),
            'track_confidence_min_median_p90_p99_max': None if not len(track_p) else torch.quantile(track_p, track_p.new_tensor([0., .5, .9, .99, 1.])).tolist(),
            'track_confidence_ge_0_5': int((track_p >= CFG.confidence).sum()),
            'confidence_ge_0_5': int((p >= CFG.confidence).sum()), 'invalid_detection_boxes': int((~valid[:k]).sum()),
            'valid_confidence_candidates': candidates, 'detection_nms_kept': kept,
            'accepted_track_query_indices': [k+i for i in accepted], 'accepted_track_suppressed': suppressed,
            'actual_birth_query_indices': actual, 'actual_birth_ids': births,
            'post_active': result.stats['post_active'], 'post_inactive': result.stats['post_inactive'],
            'bbox_cxcywh_min': boxes[:k].min(0).values.tolist(), 'bbox_cxcywh_max': boxes[:k].max(0).values.tolist(),
            'boxes_with_edges_outside_unit_image': int(((edges < 0) | (edges > 1)).any(-1).sum()),
            'finite': bool(torch.isfinite(boxes).all() and torch.isfinite(confidence).all()),
            'replay_equals_runtime': True, 'confidence_threshold': CFG.confidence,
            'detection_nms_strict_gt': CFG.det_nms, 'track_nms_strict_gt': CFG.track_nms}
