import torch


def valid_boxes(boxes):
    return torch.isfinite(boxes).all(-1) & (boxes[..., 2:] > 0).all(-1)


def xyxy(boxes):
    return torch.cat((boxes[..., :2] - boxes[..., 2:] / 2,
                      boxes[..., :2] + boxes[..., 2:] / 2), -1)


def iou(a, b):
    """Broadcastable aligned IoU for normalized cxcywh, with natural gradients."""
    aa, bb = xyxy(a), xyxy(b)
    wh = (torch.minimum(aa[..., 2:], bb[..., 2:]) -
          torch.maximum(aa[..., :2], bb[..., :2])).clamp(min=0)
    inter = wh.prod(-1)
    area_a = a[..., 2:].clamp(min=0).prod(-1)
    area_b = b[..., 2:].clamp(min=0).prod(-1)
    result = (inter / (area_a + area_b - inter).clamp(min=1e-12)).clamp(0, 1)
    return torch.where(valid_boxes(a) & valid_boxes(b), result, torch.zeros_like(result))


@torch.no_grad()
def nms(boxes, scores, keys, threshold):
    # B: strict >, score descending, deterministic integer key ascending.
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), keys[i]))
    kept = []
    for i in order:
        if not bool(valid_boxes(boxes[i])) or not bool(torch.isfinite(scores[i])):
            continue
        if all(float(iou(boxes[i], boxes[j])) <= threshold for j in kept):
            kept.append(i)
    return kept
