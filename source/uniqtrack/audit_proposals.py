"""UNAPPROVED offline research references. Not imported by tracker/training/cache.

These functions test proposals, never select production labels or losses.
All outcome GT is consumed after prediction. Geometry association has no access
to historical or GT identity keys; identity equality is evaluated only afterwards.
"""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .geometry import iou, valid_boxes, xyxy
from .reliability_cache import paper_soft_label


@torch.no_grad()
def centers_in_regions(boxes, regions):
    """Explicit proposal: closed boundary, no IoU threshold, no box clipping."""
    if not len(regions): return torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
    edges = xyxy(regions)
    center = boxes[:, None, :2]
    return ((center >= edges[None, :, :2]) & (center <= edges[None, :, 2:])).all(-1).any(-1)


@torch.no_grad()
def geometric_outcome_assignment(predicted_boxes, gt_boxes, ignore):
    """Track-only max-total-IoU one-to-one assignment with private unmatched dummies.

    IoU > 0 is the *explicit proposed association boundary*, not a label cutoff.
    Zero overlap cannot win against a dummy. Any positive IoU is continuous.
    No confidence, identity keys, persistence or historical priority is accepted.
    Ties follow input index order in scipy; their scientific meaning is ambiguous.
    """
    device = predicted_boxes.device
    query = torch.where(valid_boxes(predicted_boxes))[0]
    gt = torch.where(~ignore & valid_boxes(gt_boxes))[0]
    if not len(query) or not len(gt):
        return (torch.empty(0, dtype=torch.long, device=device),)*2
    overlap = iou(predicted_boxes[query, None], gt_boxes[None, gt])
    # Each row can choose a dummy (0); invalid real associations cost +1.
    costs = torch.cat((torch.where(overlap > 0, -overlap, torch.ones_like(overlap)),
                       overlap.new_zeros(len(query), len(query))), dim=1)
    rows, columns = linear_sum_assignment(costs.cpu().double().numpy())
    pairs = [(int(query[r]), int(gt[c])) for r, c in zip(rows, columns) if c < len(gt) and overlap[r, c] > 0]
    return tuple(torch.tensor(v, dtype=torch.long, device=device) for v in zip(*pairs)) if pairs else (
        torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device))


@torch.no_grad()
def candidate_outcome_labels(outputs, target, historical_identities, annotated=True):
    """Offline only: match present track boxes, then compare identities, then mask.

    Valid-GT association wins over ignored regions. Unmatched track centers inside
    ignore regions are unsupervisable. Unknown history/assigned ID or incomplete
    annotations mask. Missing prediction is zero if the outcome is annotated.
    Invalid produced boxes mask, rather than masquerade as a missing prediction.
    """
    indices = sorted(historical_identities)
    present = [q for q in indices if 0 <= q < len(outputs['pred_boxes'])]
    boxes = outputs['pred_boxes'][present]
    ignore = target.get('ignore', torch.zeros(len(target['boxes']), dtype=torch.bool, device=boxes.device))
    local, destination = geometric_outcome_assignment(boxes, target['boxes'], ignore)
    mapping = {present[int(q)]: int(g) for q, g in zip(local, destination)}
    ignored_centers = centers_in_regions(boxes, target['boxes'][ignore])
    ignored_queries = {q for q, masked in zip(present, ignored_centers) if masked and q not in mapping}
    keys = target.get('train_keys', [None]*len(target['boxes']))
    labels = {}
    for q in indices:
        predicted, g = q in present, mapping.get(q)
        box = outputs['pred_boxes'][q] if predicted else None
        invalid = predicted and (not bool(valid_boxes(box)) or not bool(torch.isfinite(outputs['pred_logits'][q]).all()))
        label = paper_soft_label(None if invalid else box,
            outputs['pred_logits'][q, 0].sigmoid() if predicted and not invalid else 0.,
            target['boxes'][g] if g is not None else None, historical_identities[q],
            keys[g] if g is not None else None, annotated=annotated,
            ignored=q in ignored_queries or invalid)
        labels[q] = dict(label, assigned_gt_index=g, proposal_only=True)
    return labels


@torch.no_grad()
def proposed_ignore_query_mask(boxes, ignore_boxes, positive_query_indices):
    """Closed-center containment; positive matched queries always take precedence.

    Call independently per main/aux/encoder/DN prediction. DN positives must come
    from fixed dn_positive_idx, never a fresh Hungarian assignment.
    """
    mask = centers_in_regions(boxes.detach(), ignore_boxes.detach())
    mask[positive_query_indices] = False
    return mask


def proposed_vfl_reference(outputs, targets, indices, num_boxes, alpha=.75, gamma=2.):
    """Standalone UNAPPROVED reference for the locked VFL; no production hook.

    Multiply unreduced BCE by unmatched-query keep mask; leave original valid GT
    denominator and query reduction intact. Box/GIoU, matching and DN unchanged.
    """
    # Preserve the upstream's exact IoU arithmetic (xyxy area, rather than the
    # tracker helper's cxcywh area) for bitwise no-ignore equivalence.
    from .upstream import load_modules
    load_modules()
    from src.zoo.rtdetr.box_ops import box_iou, box_cxcywh_to_xyxy
    logits = outputs['pred_logits']
    scores = torch.zeros_like(logits)
    onehot = torch.zeros_like(logits)
    keep = torch.ones_like(logits[..., 0], dtype=torch.bool)
    for batch, (source, destination) in enumerate(indices):
        labels = targets[batch]['labels'][destination]
        matrix, _ = box_iou(box_cxcywh_to_xyxy(outputs['pred_boxes'][batch, source]),
                            box_cxcywh_to_xyxy(targets[batch]['boxes'][destination]))
        overlap = matrix.diag().detach()
        onehot[batch, source, labels] = 1
        scores[batch, source, labels] = overlap
        ignore = targets[batch].get('ignore', torch.zeros(len(targets[batch]['boxes']), dtype=torch.bool, device=logits.device))
        keep[batch] = ~proposed_ignore_query_mask(outputs['pred_boxes'][batch], targets[batch]['boxes'][ignore], source)
    weight = alpha*logits.sigmoid().detach().pow(gamma)*(1-onehot)+scores
    values = F.binary_cross_entropy_with_logits(logits, scores, weight=weight, reduction='none')
    return (values*keep[..., None]).mean(1).sum()*logits.shape[1]/num_boxes
