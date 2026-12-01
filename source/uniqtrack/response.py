import torch
from torch import nn
from torch.nn import functional as F
from .config import CFG


class ResponsePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(CFG.hidden, 1)

    def forward(self, pre_hybrid_features):
        return self.linear(pre_hybrid_features).squeeze(-1).sigmoid()


@torch.no_grad()
def allocate(probabilities, valid_image_points=None, threshold=CFG.response_threshold):
    """Single image; valid mask excludes batch padding, never dataset ignore areas."""
    p = probabilities.flatten()
    if valid_image_points is not None:
        p = p[valid_image_points.flatten()]
    if p.numel() == 0 or not torch.isfinite(p).all():
        raise ValueError('Response density requires finite nonempty per-image points')
    n = p.numel()
    count = int((p >= threshold).sum())
    # Exact integer ceil avoids float32 rounding at rational density boundaries.
    k = CFG.kmin + (count * (CFG.kmax - CFG.kmin) + n - 1) // n
    return count / n, min(CFG.kmax, max(CFG.kmin, k))


def response_points(side, strides=(8, 16, 32), device=None, dtype=None):
    """Token centers in the same normalized xy frame as cxcywh boxes.

    Order follows the encoder input projections: stride 8, then 16, then 32,
    row-major. Resize cancels in normalized coordinates, so a view box and these
    centers meet without a second transform. This does not change response_targets.
    """
    if any(int(side) % int(stride) != 0 for stride in strides):
        raise ValueError('Image side must contain every response stride')
    points = []
    for stride in strides:
        count = int(side) // int(stride)
        axis = (torch.arange(count, device=device, dtype=dtype) + 0.5) * stride / side
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing='ij')
        points.append(torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), -1))
    return torch.cat(points, 0)


def foreground_topk(logits, k):
    if not 0 < k <= logits.shape[-2]:
        raise ValueError('Insufficient encoder candidates for requested K; no fake padding')
    return torch.argsort(logits.max(-1).values, dim=-1, descending=True, stable=True)[..., :k]


@torch.no_grad()
def response_targets(points, boxes):
    boxes = boxes[torch.isfinite(boxes).all(-1) & (boxes[:, 2:] > 0).all(-1)]
    if not len(boxes):
        return points.new_zeros(len(points))
    dxy = (points[:, None] - boxes[None, :, :2]).abs() / (boxes[None, :, 2:] / 2)
    inside = (dxy <= 1).all(-1)
    targets = (1 - (dxy.square().sum(-1) / 2).sqrt()).clamp(min=0)
    return (targets * inside).max(-1).values


def masked_bce(prediction, target, mask):
    # Select before BCE: ignored NaN targets must never enter arithmetic/autograd.
    if not bool(mask.any()):
        return prediction.sum() * 0
    return F.binary_cross_entropy(prediction[mask].clamp(CFG.eps, 1-CFG.eps),
                                  target.detach()[mask])


@torch.no_grad()
def response_eligibility(points, boxes, ignore, valid_points=None):
    """Closed point-in-box Ignore mask; valid Person coverage takes precedence.

    All inputs are normalized in the same augmented view. Padding is never
    promoted by a positive GT and never enters response density supervision.
    """
    from .geometry import xyxy, valid_boxes
    def covered(regions):
        regions=regions[valid_boxes(regions)]
        if not len(regions):return torch.zeros(len(points),dtype=torch.bool,device=points.device)
        edges=xyxy(regions)
        return ((points[:,None]>=edges[None,:,:2]) &
                (points[:,None]<=edges[None,:,2:])).all(-1).any(-1)
    image_valid=torch.isfinite(points).all(-1) & ((points>=0)&(points<=1)).all(-1)
    if valid_points is not None:image_valid &= valid_points.to(device=points.device,dtype=torch.bool)
    return image_valid & (~covered(boxes[ignore]) | covered(boxes[~ignore]))
