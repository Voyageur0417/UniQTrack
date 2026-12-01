"""BASELINE-R3 diagnostic criterion. Default training does not import this module.

Compared with OptionalIgnoreCriterion, the only change is the unmatched-query
classification keep mask. Matching, box loss, positives, and the production
criterion stay unchanged.

A query that the production mask would zero keeps a negative classification
loss only when all of the following hold:

- it is unmatched;
- its center lies in at least one class-3 car box;
- its center lies in no other ignore class and in no pedestrian box;
- its IoU with every valid pedestrian is below 0.5.

Bicycles, motorbikes, occluders, static people, distractors, reflections, and
people on vehicles stay masked. Those classes either are people or frequently
contain people in MOT17.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .audit_proposals import centers_in_regions
from .geometry import iou
from .ignore_reference import prepare_ignore_targets

CAR = 3


def selective_keep(boxes, raw_target, positive_query_indices):
    raw = raw_target['raw_gt']
    classes = raw[:, 7].to(dtype=torch.long)
    ignore = raw_target['ignore']
    regions = raw_target['boxes']
    any_ignore = centers_in_regions(boxes.detach(), regions[ignore].detach())
    protected = ignore & (classes != CAR)
    in_protected = centers_in_regions(boxes.detach(), regions[protected].detach())
    pedestrians = regions[~ignore]
    in_person = centers_in_regions(boxes.detach(), pedestrians.detach())
    if len(pedestrians):
        overlap = iou(boxes.detach()[:, None], pedestrians.detach()[None]).amax(-1)
    else:
        overlap = torch.zeros(len(boxes), device=boxes.device)
    restore = any_ignore & ~in_protected & ~in_person & (overlap < 0.5)
    mask = any_ignore & ~restore
    mask[positive_query_indices] = False
    return ~mask


def selective_vfl(outputs, targets, raw_targets, indices, num_boxes, alpha=.75, gamma=2.):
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
        keep[batch] = selective_keep(outputs['pred_boxes'][batch], raw_targets[batch], source)
    weight = alpha*logits.sigmoid().detach().pow(gamma)*(1-onehot)+scores
    values = F.binary_cross_entropy_with_logits(logits, scores, weight=weight, reduction='none')
    return (values*keep[..., None]).mean(1).sum()*logits.shape[1]/num_boxes


class SelectiveNegativeCriterion(nn.Module):
    def __init__(self, official):
        super().__init__()
        self.official = official
        self.enabled = True
        self.last_trace = []

    def forward(self, outputs, raw_targets, matcher=None):
        prepared = prepare_ignore_targets(raw_targets)
        targets = prepared.valid
        from .upstream import load_modules
        load_modules()
        from src.misc.dist import get_world_size, is_dist_available_and_initialized
        number = torch.as_tensor([sum(len(t['labels']) for t in targets)], dtype=torch.float,
                                 device=outputs['pred_logits'].device)
        if is_dist_available_and_initialized(): torch.distributed.all_reduce(number)
        denominator = torch.clamp(number/get_world_size(), min=1).item()
        match = self.official.matcher if matcher is None else matcher
        self.last_trace = []
        losses = {}

        def branch(prediction, assignment, norm, suffix, name):
            for loss in self.official.losses:
                if loss == 'vfl':
                    terms = {'loss_vfl': selective_vfl(prediction, targets, raw_targets, assignment, norm,
                                                       self.official.alpha, self.official.gamma)}
                elif loss == 'boxes': terms = self.official.get_loss(loss, prediction, targets, assignment, norm)
                else: raise ValueError('Reference supports only the locked vfl/boxes objectives')
                losses.update({key+suffix: value*self.official.weight_dict[key] for key, value in terms.items()
                               if key in self.official.weight_dict})
            self.last_trace.append({'branch': name, 'positive_queries': [a[0].tolist() for a in assignment]})
        main = {k: v for k, v in outputs.items() if 'aux' not in k}
        branch(main, match(main, targets), denominator, '', 'main')
        for i, prediction in enumerate(outputs.get('aux_outputs', [])):
            branch(prediction, match(prediction, targets), denominator, f'_aux_{i}', f'aux_{i}')
        if 'dn_aux_outputs' in outputs:
            assignment = self.official.get_cdn_matched_indices(outputs['dn_meta'], targets)
            for i, prediction in enumerate(outputs['dn_aux_outputs']):
                branch(prediction, assignment, denominator*outputs['dn_meta']['dn_num_group'], f'_dn_{i}', f'dn_{i}')
        return losses
