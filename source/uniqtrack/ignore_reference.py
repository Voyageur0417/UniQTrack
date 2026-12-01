"""Independent OPTIONAL Ignore criterion reference, never the formal default.

Retains raw targets and explicit valid-index views. Only unmatched classification
rows centered in closed ignore rectangles are masked. All official regression,
matching, weights, branch reductions and DN positive indices are preserved.
"""
from dataclasses import dataclass
import torch
from torch import nn
from .audit_proposals import proposed_vfl_reference, proposed_ignore_query_mask
from .mot_training import IgnoreRegionTrainingBlocker


@dataclass
class PreparedIgnoreTargets:
    raw: list
    valid: list
    valid_source_indices: list
    ignore_boxes: list


def prepare_ignore_targets(raw_targets):
    valid, indices, regions = [], [], []
    for raw in raw_targets:
        keep = torch.where(~raw['ignore'])[0]
        count = len(raw['boxes'])
        target = {}
        for k, v in raw.items():
            if k == 'raw_gt': target[k] = v  # Complete annotations retained, not a filtered raw source.
            elif isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == count: target[k] = v[keep]
            elif isinstance(v, list) and len(v) == count: target[k] = [v[i] for i in keep.tolist()]
            else: target[k] = v
        target['source_gt_indices'] = keep
        valid.append(target)
        indices.append(keep)
        regions.append(raw['boxes'][raw['ignore']])
    return PreparedIgnoreTargets(raw_targets, valid, indices, regions)


class OptionalIgnoreCriterion(nn.Module):
    def __init__(self, official, enabled=False, audit_overlap=False):
        super().__init__()
        self.official = official
        self.enabled = enabled
        self.audit_overlap = audit_overlap
        self.last_trace = []

    def forward(self, outputs, raw_targets, matcher=None):
        if not self.enabled:
            if any('ignore' in t and bool(t['ignore'].any()) for t in raw_targets):
                raise IgnoreRegionTrainingBlocker('Optional reference disabled; formal Ignore training remains blocked')
            return self.official(outputs, raw_targets)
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
        combined = []
        for target, ignore in zip(targets, prepared.ignore_boxes):
            combined.append(dict(target, boxes=torch.cat((target['boxes'], ignore)),
                labels=torch.cat((target['labels'], target['labels'].new_zeros(len(ignore)))),
                ignore=torch.cat((torch.zeros(len(target['boxes']), dtype=torch.bool, device=ignore.device),
                                  torch.ones(len(ignore), dtype=torch.bool, device=ignore.device)))))

        def branch(prediction, assignment, norm, suffix, name):
            for loss in self.official.losses:
                if loss == 'vfl':
                    terms = {'loss_vfl': proposed_vfl_reference(prediction, combined, assignment, norm,
                                                               self.official.alpha, self.official.gamma)}
                elif loss == 'boxes': terms = self.official.get_loss(loss, prediction, targets, assignment, norm)
                else: raise ValueError('Reference supports only the locked vfl/boxes objectives')
                losses.update({key+suffix: value*self.official.weight_dict[key] for key, value in terms.items()
                               if key in self.official.weight_dict})
            masks = [proposed_ignore_query_mask(prediction['pred_boxes'][b], prepared.ignore_boxes[b], a[0])
                     for b, a in enumerate(assignment)]
            self.last_trace.append({'branch': name, 'normalizer': norm,
                'queries': prediction['pred_logits'].shape[1], 'masked_queries': [m.nonzero().flatten().tolist() for m in masks],
                'positive_queries': [a[0].tolist() for a in assignment],
                'positive_source_gt_indices': [prepared.valid_source_indices[b][a[1]].tolist() for b, a in enumerate(assignment)]})
            self.last_trace[-1]['masked_counts']=[int(m.sum()) for m in masks]
            if self.audit_overlap:
                from .geometry import iou
                from .audit_proposals import centers_in_regions
                examples=[]
                for b, regions in enumerate(prepared.ignore_boxes):
                    boxes=prediction['pred_boxes'][b].detach()
                    overlap=(iou(boxes[:,None],regions[None])>0).any(-1) if len(regions) else torch.zeros(len(boxes),dtype=torch.bool,device=boxes.device)
                    outside=overlap & ~centers_in_regions(boxes,regions)
                    indices=outside.nonzero().flatten()
                    examples.append({'count':len(indices),'query_indices':indices[:5].tolist(),
                        'boxes':boxes[indices[:5]].tolist(),
                        'definition':'positive_area_overlap_but_center_outside_closed_ignore_not_masked_by_this_policy'})
                self.last_trace[-1]['outside_center_overlapping_ignore']=examples

        main = {k: v for k, v in outputs.items() if 'aux' not in k}
        branch(main, match(main, targets), denominator, '', 'main')
        for i, prediction in enumerate(outputs.get('aux_outputs', [])):
            branch(prediction, match(prediction, targets), denominator, f'_aux_{i}', f'aux_{i}')
        if 'dn_aux_outputs' in outputs:
            assignment = self.official.get_cdn_matched_indices(outputs['dn_meta'], targets)
            for i, prediction in enumerate(outputs['dn_aux_outputs']):
                branch(prediction, assignment, denominator*outputs['dn_meta']['dn_num_group'], f'_dn_{i}', f'dn_{i}')
        return losses
