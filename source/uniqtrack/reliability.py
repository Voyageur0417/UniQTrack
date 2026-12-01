import torch
from torch import nn
from .config import CFG
from .geometry import iou


class ReliabilityPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(256, 32), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, query, last_conf, age, kalman_box, stored_box):
        age_scaled = (age.to(query.dtype) / 100).clamp(max=1)
        inputs = torch.cat((last_conf[..., None], age_scaled[..., None],
                            iou(kalman_box.detach(), stored_box.detach())[..., None],
                            self.projection(query)), -1)
        return self.mlp(inputs).squeeze(-1)

    def freeze(self):
        self.requires_grad_(False)
        return self


@torch.no_grad()
def route(scores):
    return (scores < CFG.reliability_low,
            (scores >= CFG.reliability_low) & (scores < CFG.reliability_high),
            scores >= CFG.reliability_high)
