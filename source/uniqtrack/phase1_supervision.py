"""Explicit experimental targets; identity outcome never uses priority assignment."""
import torch
from .audit_proposals import candidate_outcome_labels,centers_in_regions
from .geometry import iou
from .persistent_writer import quality_descriptors
from .response import masked_bce
from .mot_training import ThreeImageTrainer

@torch.no_grad()
def independent_labels(outputs,target,history):
    labels=candidate_outcome_labels(outputs,target,history)
    valid=~target.get('ignore',torch.zeros(len(target['boxes']),device=target['boxes'].device,dtype=torch.bool))
    gt=target['boxes'][valid]
    for q,item in labels.items():
        overlaps=iou(outputs['pred_boxes'][q,None],gt) if len(gt) else outputs['pred_boxes'].new_empty(0)
        top=overlaps.sort(descending=True).values
        ambiguous=bool(len(top)>1 and top[1]>=.5)
        weak=bool(len(top) and top[0]>0 and top[0]<.5)
        item['independent_identity_valid']=bool(item['valid_mask'] and not ambiguous and not weak)
        item['ambiguous']=ambiguous;item['weak']=weak
    return labels

class SupervisionTrainer(ThreeImageTrainer):
    quality_mode='visibility_only'
    def local_quality(self,result,target,assignment,*,raw_target):
        original,terms=super().local_quality(result,target,assignment,raw_target=raw_target)
        if self.bootstrap or not result.entry:return original,terms
        if self.quality_mode not in ('visibility_only','identity_only','combined'):raise ValueError('quality_mode')
        if self.quality_mode=='visibility_only':return original,terms
        k=result.stats['detection']
        history={k+i:self.sidecar.get(s.track_id) for i,s in enumerate(result.entry)}
        gt=dict(raw_target,boxes=raw_target['original_boxes'])
        labels=independent_labels({a:b[0] for a,b in result.original_outputs.items()},gt,history)
        conf=result.original_outputs['pred_logits'][0,k:,0].sigmoid()
        boxes=result.original_outputs['pred_boxes'][0,k:]
        desc=quality_descriptors(conf,boxes,torch.stack([s.kalman_mean[:4] for s in result.entry]),
             result.embeddings[k:],torch.stack([s.appearance for s in result.entry]),result.reliability)
        mask=torch.tensor([labels[k+i]['independent_identity_valid'] for i in range(len(result.entry))],device=boxes.device)
        y=boxes.new_tensor([labels[k+i]['q_id'] for i in range(len(result.entry))])
        identity=masked_bce(desc[:,2],y,result.correction & mask)
        # Keep confidence/position and overall quality coefficient unchanged.
        id_term=identity if self.quality_mode=='identity_only' else .5*(identity+terms['id'])
        terms=dict(terms,id=id_term,independent_identity=identity,independent_valid=mask.sum().float())
        return terms['conf']+2*terms['pos']+id_term,terms

def reliability_targets(records,kind):
    if kind not in ('original','no_identity','independent'):raise ValueError(kind)
    if kind=='original':return [r['y_rel'] for r in records]
    if kind=='no_identity':return [(r['q_loc']+r['q_conf'])/2 for r in records]
    return [r['independent_y_rel'] for r in records]
