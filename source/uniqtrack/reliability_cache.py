"""Detached, auditable schema; no real cache or pretrained predictor is claimed."""
from dataclasses import dataclass, asdict
import hashlib
import json
import torch
from .geometry import iou


@dataclass(frozen=True)
class CacheRecord:
    source_ckpt_sha256: str
    dataset: str
    sequence: str
    partition: str
    frame_prev: int
    frame_now: int
    track_online_id: int
    train_gt_global_id_or_null: int | None
    last_conf: float
    age: int
    b_store: list
    b_kal: list
    q_prev: list
    b_dec: list | None
    current_conf: float
    matched_gt_id_or_null: int | None
    gt_box: list | None
    q_loc: float
    q_conf: float
    q_id: float
    y_rel: float
    valid_mask: bool
    manifest_sha256: str
    code_commit: str
    augmentation_seed: int
    assignment_source: str = 'main_IdentityMatcher'
    schema_revision: str = 'P0-R1'

    def validate(self):
        if self.partition != 'train' or self.frame_now != self.frame_prev+1:
            raise ValueError('Cache must use adjacent TRAIN frames')
        if len(self.q_prev) != 256 or len(self.b_store) != 4 or len(self.b_kal) != 4:
            raise ValueError('Cache tensor dimension mismatch')
        for digest in (self.source_ckpt_sha256, self.manifest_sha256):
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('A real checkpoint/manifest SHA256 is mandatory')
        if not all(0 <= v <= 1 for v in (self.q_loc, self.q_conf, self.q_id, self.y_rel)):
            raise ValueError('Invalid quality range')
        if abs(self.y_rel - (self.q_loc+self.q_conf+self.q_id)/3) > 1e-6:
            raise ValueError('Inconsistent soft target')
        if self.valid_mask and self.train_gt_global_id_or_null is None:
            raise ValueError('Undefined historical identity cannot supervise reliability')
        return self


@torch.no_grad()
def paper_soft_label(box_dec, conf, gt_box, historical_identity, matched_identity,
                     annotated=True, ignored=False):
    """Eq.(7). Assignment is supplied explicitly, never inferred with an IoU cutoff.

    No assignment: loc/id=0, keep prediction confidence. No prediction: all zero.
    Missing annotation/ignored/unknown historical or matched GT identity: mask.
    """
    valid = annotated and not ignored and historical_identity is not None
    if box_dec is not None and gt_box is not None and matched_identity is None:
        valid = False
    loc = float(iou(box_dec.detach(), gt_box.detach())) if box_dec is not None and gt_box is not None else 0.
    confidence = float(conf) if box_dec is not None else 0.
    identity = float(box_dec is not None and gt_box is not None and
                     matched_identity is not None and matched_identity == historical_identity)
    return {'q_loc': loc, 'q_conf': confidence, 'q_id': identity,
            'y_rel': (loc+confidence+identity)/3, 'valid_mask': valid}


def thresholded_cache_label(*args, **kwargs):
    raise RuntimeError('LABEL-CONFLICT policy RETIRED by P0-R1: IoU truncation forbidden; use paper_soft_label')


@torch.no_grad()
def labels_from_assignment(outputs, target, historical_identities, assignment,
                           annotated=True, ignored_queries=(), foreground_class=0):
    """Build detached track labels from the generating model's main task assignment.

    outputs are per-image [Q,C]/[Q,4]. historical_identities maps track query index
    to TRAIN-only identity key. No rematching/threshold/survival objective is added.
    """
    source, destination = assignment
    if len(source.unique()) != len(source) or len(destination.unique()) != len(destination):
        raise ValueError('Primary task assignment must be one-to-one')
    mapping = {int(q): int(g) for q,g in zip(source,destination)}
    keys = target.get('train_keys',[None]*len(target['boxes']))
    ignore = target.get('ignore',torch.zeros(len(keys),dtype=torch.bool))
    ignored_identities = {key for key,masked in zip(keys,ignore) if bool(masked) and key is not None}
    labels = {}
    for query,history in historical_identities.items():
        predicted = query < len(outputs['pred_boxes'])
        gt_index = mapping.get(query)
        if gt_index is not None and not 0 <= gt_index < len(keys):
            raise ValueError('Invalid GT index in main assignment')
        ignored = (query in ignored_queries or history in ignored_identities or
                   (gt_index is not None and bool(ignore[gt_index])))
        box = outputs['pred_boxes'][query] if predicted else None
        confidence = outputs['pred_logits'][query,foreground_class].sigmoid() if predicted else 0.
        gt_box = target['boxes'][gt_index] if gt_index is not None else None
        matched = keys[gt_index] if gt_index is not None else None
        labels[query] = paper_soft_label(box,confidence,gt_box,history,matched,annotated,ignored)
    return labels


def record_hash(record):
    record.validate()
    return hashlib.sha256(json.dumps(asdict(record), sort_keys=True, allow_nan=False).encode()).hexdigest()
