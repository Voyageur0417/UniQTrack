import torch
from torch import nn
from torch.nn import functional as F
from .geometry import iou
from .config import CFG
from .response import masked_bce
from .upstream import reconstruction_config


def quality_descriptors(conf, box_dec, box_kal, appearance_cur, appearance_hist, reliability):
    position = iou(box_dec, box_kal.detach())
    identity = (1 + F.cosine_similarity(appearance_cur, appearance_hist, dim=-1, eps=CFG.eps)) / 2
    return torch.stack((conf, position, identity, reliability), -1)


class QualityWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(256, 256)
        self.channel_gate = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 256), nn.Sigmoid())
        self.appearance_gate = nn.Linear(256, 1)
        self.norm = nn.LayerNorm(256)
        # 'reliability' is the original fourth channel. H3 does not feed the untrained predictor.
        self.quality_control = 'reliability'
        self.write_calls = 0
        self.write_delta_sum = 0.0
        self.write_gate_sum = 0.0
        self.write_suppressed = 0

    def reset_write_stats(self):
        self.write_calls = 0
        self.write_delta_sum = 0.0
        self.write_gate_sum = 0.0
        self.write_suppressed = 0

    def apply_quality_control(self, descriptors):
        if self.quality_control == 'reliability':
            return descriptors
        if self.quality_control == 'plain':
            return torch.ones(descriptors.shape, device=descriptors.device, dtype=descriptors.dtype)
        if self.quality_control == 'confidence_proxy':
            # Fourth channel is the observable confidence, not ReliabilityPredictor.
            return torch.cat((descriptors[..., :3], descriptors[..., :1]), -1)
        raise ValueError('Unknown writer quality control')

    def forward(self, decoded, previous, current_appearance, historical_appearance,
                descriptors, fixed_gate=None):
        candidate = self.gru(decoded, previous)
        if fixed_gate is None:
            controlled = self.apply_quality_control(descriptors)
            gate = self.channel_gate(controlled)
            appearance_gate = self.appearance_gate(gate).sigmoid()
        else:
            if fixed_gate not in (0., 0.5, 1.):
                raise ValueError('Supported fixed controls: 0 / 0.5 / 1')
            gate = torch.full_like(candidate, fixed_gate)
            appearance_gate = gate[..., :1]
        q = self.norm(gate * candidate + (1-gate) * previous)
        e = F.normalize(appearance_gate * current_appearance +
                        (1-appearance_gate) * historical_appearance, dim=-1, eps=CFG.eps)
        with torch.no_grad():
            self.write_calls += int(q.shape[0])
            self.write_delta_sum += float((q - previous).detach().float().norm(dim=-1).sum())
            gate_mean = gate.detach().float().mean(dim=-1)
            self.write_gate_sum += float(gate_mean.sum())
            self.write_suppressed += int((gate_mean < 0.5).sum())
        return q, e, gate, appearance_gate


def quality_loss(descriptors, correction, foreground, box_dec, gt_boxes,
                 conf_valid, pos_valid, visibility, visibility_valid, history_valid):
    target_iou = iou(box_dec.detach(), gt_boxes.detach())
    conf_target = torch.where(foreground.bool(), target_iou, torch.zeros_like(target_iou))
    terms = {
        'conf': masked_bce(descriptors[..., 0], conf_target, correction & conf_valid),
        'pos': masked_bce(descriptors[..., 1], target_iou, correction & pos_valid),
        'id': masked_bce(descriptors[..., 2], visibility,
                         correction & visibility_valid & history_valid),
    }
    weights = reconstruction_config()['tracker_loss']['quality_terms']
    return (weights['confidence']*terms['conf'] + weights['position']*terms['pos'] +
            weights['identity_visibility']*terms['id']), terms
