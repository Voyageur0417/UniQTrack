"""Isolated G2-FTT-03 assignment. Production IdentityMatcher is not replaced.

A historical Track Query keeps its GT when IoU is at least 0.5. Below that,
the GT enters the same Detection Hungarian as the other free valid GT. The
Track Query loses the positive only when that Hungarian winner is a Detection
Query whose IoU is also at least 0.5. Otherwise the original Track assignment
is restored. Online track ids and existing train keys are not touched here.
"""
import torch

from .geometry import iou
from .matcher import IdentityMatcher, TrackIdentity
from .mot_training import ThreeImageTrainer


def _pair_iou(query_box, gt_box):
    return float(iou(query_box, gt_box))


def _score(logits, index):
    return float(logits[index, 0].sigmoid())


class ConditionalAssignmentMatcher(torch.nn.Module):
    def __init__(self, upstream_matcher, n_detection, tracks):
        super().__init__()
        self.upstream_matcher = upstream_matcher
        self.n_detection = n_detection
        self.tracks = tracks
        self.last_report = None

    @torch.no_grad()
    def forward(self, outputs, targets):
        result = []
        reports = []
        for batch, gt in enumerate(targets):
            pairs, report = self._match_one(
                outputs['pred_boxes'][batch], outputs['pred_logits'][batch], gt, self.tracks[batch])
            pairs.sort()
            device = outputs['pred_logits'].device
            src = torch.tensor([i for i, _ in pairs], device=device, dtype=torch.long)
            dst = torch.tensor([j for _, j in pairs], device=device, dtype=torch.long)
            if len(dst.unique()) != len(dst):
                raise AssertionError('ASSIGNMENT_INTEGRITY_BLOCKED: duplicate GT positive')
            if len(src.unique()) != len(src):
                raise AssertionError('ASSIGNMENT_INTEGRITY_BLOCKED: duplicate query positive')
            result.append((src, dst))
            reports.append(report)
        self.last_report = reports[0] if len(reports) == 1 else {'batches': reports}
        return result

    def _match_one(self, boxes, logits, gt, tracks):
        count = len(gt['boxes'])
        ignore = gt.get('ignore', torch.zeros(count, dtype=torch.bool, device=gt['boxes'].device))
        keys = gt.get('train_keys', [None] * count)
        available = [j for j in range(count) if not bool(ignore[j])]
        locked, conditional = [], []
        occupied = set()
        width = logits.shape[0]
        for track in sorted(tracks, key=lambda item: (item.birth_frame, item.online_id)):
            if track.query_index >= width:
                continue
            if track.query_index < self.n_detection:
                raise AssertionError('ASSIGNMENT_INTEGRITY_BLOCKED: track slot overlaps detection queries')
            if track.train_key is None:
                continue
            matching = [j for j in available if keys[j] == track.train_key and j not in occupied]
            if not matching:
                continue
            j = matching[0]
            overlap = _pair_iou(boxes[track.query_index], gt['boxes'][j])
            occupied.add(j)
            row = {'query': track.query_index, 'gt': j, 'iou': overlap,
                   'online_id': track.online_id, 'train_key': track.train_key}
            if overlap >= 0.5:
                locked.append(row)
            else:
                conditional.append(row)
        locked_gt = {row['gt'] for row in locked}
        remaining = sorted((j for j in available if j not in locked_gt),
                           key=lambda j: (keys[j] is None, str(keys[j]), j))
        det_pairs = []
        if remaining and self.n_detection:
            detection = {
                'pred_logits': logits[None, :self.n_detection],
                'pred_boxes': boxes[None, :self.n_detection],
            }
            subset = {'boxes': gt['boxes'][remaining], 'labels': gt['labels'][remaining]}
            source, destination = self.upstream_matcher(detection, [subset])[0]
            det_pairs = [(int(i), remaining[int(j)]) for i, j in zip(source, destination)]
            if len({query for query, _gt in det_pairs}) != len(det_pairs):
                raise AssertionError('ASSIGNMENT_INTEGRITY_BLOCKED: one Detection Query matched two GT')
        det_of_gt = {gt_index: query for query, gt_index in det_pairs}
        final = [(row['query'], row['gt']) for row in locked]
        transferred, kept = [], []
        for row in conditional:
            det = det_of_gt.get(row['gt'])
            det_iou = _pair_iou(boxes[det], gt['boxes'][row['gt']]) if det is not None else None
            legal = det is not None and det_iou >= 0.5
            if legal:
                transferred.append({
                    'track_query': row['query'], 'det_query': det, 'gt': row['gt'],
                    'track_iou': row['iou'], 'det_iou': det_iou,
                    'track_score': _score(logits, row['query']),
                    'det_score': _score(logits, det),
                    'online_id': row['online_id'], 'train_key': row['train_key'],
                })
            else:
                kept.append(dict(row, reason='no_legal_det', det_query=det, det_iou=det_iou))
                final.append((row['query'], row['gt']))
        owned = {gt_index for _query, gt_index in final}
        final.extend((query, gt_index) for query, gt_index in det_pairs if gt_index not in owned)
        det_scores, track_scores = [], []
        for query, _gt_index in final:
            score = _score(logits, query)
            if query < self.n_detection:
                det_scores.append(score)
            else:
                track_scores.append(score)
        report = {
            'valid_gt': len(available),
            'locked': len(locked),
            'failed_track': len(conditional),
            'transferred': transferred,
            'kept_low_iou': kept,
            'det_positive': len(det_scores),
            'track_positive': len(track_scores),
            'det_positive_scores': det_scores,
            'track_positive_scores': track_scores,
            'positive_queries': [query for query, _gt_index in final],
        }
        return final, report


class ConditionalAssignmentTrainer(ThreeImageTrainer):
    """Training-only subclass. enabled=False uses the production IdentityMatcher."""

    def __init__(self, *args, enabled=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.enabled = enabled
        self.retain_logits = False
        self.main_reports = []

    def match(self, result, target, frame):
        if not self.enabled:
            return super().match(result, target, frame)
        k = result.stats['detection']
        slots = [TrackIdentity(k + i, state.track_id, frame - state.age, self.sidecar.get(state.track_id))
                 for i, state in enumerate(result.entry)]
        matcher = ConditionalAssignmentMatcher(self.criterion.matcher, k, [slots])
        assignment = matcher(result.outputs, [target])[0]
        report = dict(matcher.last_report)
        source = {int(i) for i in assignment[0].tolist()}
        for row in report['transferred']:
            if row['track_query'] in source:
                raise RuntimeError('ASSIGNMENT_INTEGRITY_BLOCKED: transferred TrackQ kept the GT positive')
        report['frame'] = frame
        report['supervised'] = bool(result.outputs['pred_logits'].requires_grad)
        if report['supervised'] and self.retain_logits:
            result.outputs['pred_logits'].retain_grad()
            report['logits'] = result.outputs['pred_logits']
        self.main_reports.append(report)
        return matcher, assignment


def production_matcher():
    """The class the default trainer still constructs."""
    return IdentityMatcher
