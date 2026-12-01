"""R4 offline diagnostics ONLY: no training, GT-conditioned inference or defaults changes."""
from collections import Counter
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from .geometry import iou, nms, valid_boxes
from .audit_proposals import centers_in_regions
from .config import CFG


def assert_train_interval(entry, start, end):
    if entry['dataset'] != 'MOT17' or type(start) is not int or type(end) is not int:
        raise ValueError('Explicit integer MOT17 TRAIN interval required')
    if not any(r['partition'] == 'train' and r['start'] <= start <= end <= r['end']
               for r in entry['ranges']):
        raise ValueError('Interval escapes one authorized TRAIN range')


def gated_assignment(overlap, threshold=.5):
    """Offline metric: max cardinality at IoU>=.5, then max summed IoU.

    Unlike positive-IoU matching followed by filtering, cannot lose feasible TPs.
    Identity/confidence never participate. .5 is a declared diagnostic boundary,
    not a training target cutoff, lifecycle threshold change or B03 proposal.
    """
    a=np.asarray(overlap, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all() or not 0 <= threshold <= 1:
        raise ValueError('Finite matrix and explicit IoU boundary required')
    n,m=a.shape
    if not n or not m: return []
    if (a < 0).any() or (a > 1).any(): raise ValueError('Not an IoU matrix')
    bonus=min(n,m)+1
    cost=np.concatenate((np.where(a>=threshold, -bonus-a, 1.), np.zeros((n,n))), axis=1)
    rows,cols=linear_sum_assignment(cost)
    return [(int(r),int(c)) for r,c in zip(rows,cols) if c<m and a[r,c]>=threshold]


def metric_match(boxes, target):
    """Valid Person wins; unmatched closed-center Ignore predictions excluded FP.

    Unknown identities still count toward detection GT, not identity metrics.
    Visibility is NOT a filter. All raw GT rows remain in the caller's target.
    """
    boxes=boxes.detach().cpu()
    gt=target['original_boxes'].detach().cpu()
    ignore=target['ignore'].cpu()
    valid=torch.where(~ignore)[0]
    overlap=iou(boxes[:,None],gt[valid][None])
    matches=[(p,int(valid[g])) for p,g in gated_assignment(overlap.numpy())]
    matched={p for p,_ in matches}
    masked=centers_in_regions(boxes,gt[ignore])
    ignored=[i for i in range(len(boxes)) if i not in matched and bool(masked[i])]
    tp=len(matches);fp=len(boxes)-tp-len(ignored);fn=len(valid)-tp
    return {'tp':tp,'fp':fp,'fn':fn,'ignored_predictions':len(ignored),
            'valid_gt':len(valid),'matches':matches,'ignored_indices':ignored}


def person_detections(boxes, scores):
    candidates=torch.where(valid_boxes(boxes)&torch.isfinite(scores)&(scores>=CFG.confidence))[0].tolist()
    kept=nms(boxes[candidates],scores[candidates],candidates,CFG.det_nms) if candidates else []
    return [candidates[i] for i in kept]


def distribution(values):
    a=np.asarray(values,dtype=float)
    if not len(a): return {'n':0,'mean':None,'median':None,'p10':None,'p90':None,'ge_0_5':0}
    if not np.isfinite(a).all(): raise FloatingPointError('Nonfinite diagnostic')
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p10':float(np.quantile(a,.1)),'p90':float(np.quantile(a,.9)),
            'ge_0_5':int((a>=.5).sum())}


class BirthFrozenInputs:
    """Independent inference ablations C/D; never touch production tracker code.

    C fixes content at its OWN birth, normal evolving reference retained.
    D fixes reference at its OWN birth, normal evolving content retained.
    These intervention trajectories diverge: NOT pure causal effects at fixed state.
    No GT, classifier, extra forward, parameter change or forced acceptance.
    """
    def __init__(self, tracker, mode):
        if mode not in ['A','B','C','D']: raise ValueError('Unknown diagnostic mode')
        self.tracker,self.mode=tracker,mode
        self.birth={};self.changed_slots=0
        self.handle=tracker.detector.decoder.decoder.register_forward_pre_hook(self.before)

    def before(self, module, args):
        if self.mode not in ['C','D']:return
        states=self.tracker.lifecycle.entry
        if args[0].shape[1] != 500+len(states):raise RuntimeError('Unexpected DN or query layout')
        q,ref=args[0].clone(),args[1].clone()
        for i,s in enumerate(states):
            if s.track_id not in self.birth:raise RuntimeError('Missing diagnostic birth state')
            bq,br=self.birth[s.track_id]
            if self.mode=='C':q[0,500+i]=bq
            else:
                from src.zoo.rtdetr.utils import inverse_sigmoid
                ref[0,500+i]=inverse_sigmoid(br)
        self.changed_slots+=len(states)
        return (q,ref,*args[2:])

    def prepare(self):
        if self.mode=='B':
            # No historical queries, unique per-frame births, NO invented persistent IDs.
            self.tracker.lifecycle.tracks=[]

    def observe(self, result):
        if self.mode not in ['C','D']:return
        for s in result.emitted:
            if result.source_queries[s.track_id]<500:
                self.birth[s.track_id]=(s.q.detach().clone(),s.ref_box.detach().clone())
        alive={s.track_id for s in self.tracker.lifecycle.tracks}
        self.birth={k:v for k,v in self.birth.items() if k in alive}

    def close(self):self.handle.remove()


class IdentityContinuity:
    """Geometry-associated internal counts, NOT MOTChallenge IDS/IDF1."""
    def __init__(self):
        self.previous={};self.last={};self.born=set();self.track_gt={};self.counts=Counter()

    def update(self, associations, birth_ids):
        # associations: online ID -> namespaced known GT identity, after all inference.
        current={}
        for online,key in associations.items():
            if key is None:continue
            if key in current:raise ValueError('Identity association must be one-to-one')
            current[key]=online
            if key in self.previous:
                self.counts['adjacent_same_id' if self.previous[key]==online else 'adjacent_changed_id']+=1
            elif key in self.last:
                self.counts['reappearance_same_id' if self.last[key]==online else 'reappearance_changed_id']+=1
            if online in self.track_gt and self.track_gt[online]!=key:self.counts['online_id_GT_change']+=1
            self.track_gt[online]=key
            if online in birth_ids:
                if key in self.born:self.counts['repeated_birth_matched_GT']+=1
                self.born.add(key)
            self.last[key]=online
        self.previous=current
        return dict(self.counts)
