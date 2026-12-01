"""ROUTE-B1 diagnostic head and labels. Not imported by the production tracker."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from .audit_proposals import centers_in_regions
from .generalization_audit import gated_assignment
from .geometry import iou, valid_boxes

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / 'reports/route_b1/preregistered_protocol.json'


def load_protocol():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    protocol['sha256'] = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    return protocol


def model_columns(protocol, name):
    groups = protocol['groups']
    columns = []
    for item in protocol['models'][name]:
        columns.extend(groups[item] if item in groups else [item])
    missing = [item for item in columns if item not in protocol['feature_columns']]
    if missing or len(columns) != len(set(columns)):
        raise ValueError(f'{name} columns are not a frozen feature subset')
    return columns


def label_track_boxes(boxes, target, positive_iou=.5, ambiguous_low=.3, distractor_iou=.5):
    """One-to-one current-observation labels. GT is a supervision input only.

    Positive: unique pedestrian match at IoU >= positive_iou.
    Duplicate: pedestrian IoU stays >= positive_iou after that match is taken.
    Masked: invalid box, ignore-center, distractor overlap, or ambiguous
    pedestrian IoU. Clear background is the only automatic negative.
    """
    boxes = boxes.detach().float().cpu()
    count = len(boxes)
    validity = np.zeros(count, dtype=np.int64)
    masked = np.ones(count, dtype=np.int64)
    duplicate = np.zeros(count, dtype=np.int64)
    matched_id = np.full(count, -1, dtype=np.int64)
    if count == 0:
        return validity, masked, duplicate, matched_id
    valid = valid_boxes(boxes).numpy()
    gt = target['original_boxes'].detach().float().cpu()
    raw = target['raw_gt'].detach().float().cpu()
    if len(gt) == 0:
        masked = np.where(valid, 0, 1).astype(np.int64)
        return validity, masked, duplicate, matched_id
    pedestrian = (raw[:, 6] != 0) & (raw[:, 7] == 1)
    pedestrian_boxes = gt[pedestrian]
    pedestrian_ids = target['raw_ids'].detach().cpu().numpy()[pedestrian.numpy()]
    if len(pedestrian_boxes):
        overlap = iou(boxes[:, None], pedestrian_boxes[None]).numpy()
        max_pedestrian = overlap.max(axis=1)
        pairs = gated_assignment(overlap, positive_iou)
    else:
        max_pedestrian = np.zeros(count, dtype=np.float64)
        pairs = []
    taken = set()
    for row, column in pairs:
        taken.add(row)
        validity[row] = 1
        masked[row] = 0
        matched_id[row] = int(pedestrian_ids[column])
    ignored = gt[~pedestrian]
    inside_ignore = centers_in_regions(boxes, ignored).numpy() if len(ignored) else np.zeros(count, dtype=bool)
    max_ignore = iou(boxes[:, None], ignored[None]).numpy().max(axis=1) if len(ignored) else np.zeros(count)
    for index in range(count):
        if index in taken:
            continue
        if not valid[index]:
            continue
        if max_pedestrian[index] >= positive_iou:
            duplicate[index] = 1
            masked[index] = 0
            continue
        uncertain = (bool(inside_ignore[index]) or max_ignore[index] >= distractor_iou
                     or ambiguous_low <= max_pedestrian[index] < positive_iou)
        if not uncertain:
            masked[index] = 0
    return validity, masked, duplicate, matched_id
