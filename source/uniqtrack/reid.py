import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import CFG


class ReIDHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256))

    def forward(self, features):
        return F.normalize(self.layers(features), dim=-1, eps=CFG.eps)


class ReIDCriterion(nn.Module):
    """Train-only classifier; never put this object in a runtime tracker."""
    def __init__(self, identities):
        super().__init__()
        self.classifier = nn.Linear(256, identities, bias=False)
        from .upstream import reconstruction_config
        settings = reconstruction_config()['tracker_loss']
        self.arc_scale = settings['arcface']['scale']
        self.arc_margin = settings['arcface']['margin']
        self.triplet_margin = settings['triplet']['margin']
        self.weights = settings['reid_terms']

    def forward(self, embeddings, identities):
        valid = identities >= 0
        x, y = embeddings[valid], identities[valid]
        if not len(y):
            return embeddings.sum()*0, {'idcls': 0., 'arcface': 0., 'triplet': 0., 'anchors': 0}
        ce = F.cross_entropy(self.classifier(x), y)
        cosine = F.linear(F.normalize(x, dim=-1), F.normalize(self.classifier.weight, dim=-1))
        # Standard monotonic ArcFace branch, margin .5 radians, scale 30.
        cosine = cosine.clamp(-1+CFG.eps, 1-CFG.eps)
        margin = self.arc_margin
        phi = cosine * math.cos(margin) - (1-cosine.square()).sqrt() * math.sin(margin)
        phi = torch.where(cosine > math.cos(math.pi-margin), phi,
                          cosine - math.sin(math.pi-margin)*margin)
        onehot = F.one_hot(y, cosine.shape[-1]).bool()
        arc = F.cross_entropy(self.arc_scale*torch.where(onehot, phi, cosine), y)
        distances = torch.cdist(x, x)
        positive = (y[:, None] == y[None, :]) & ~torch.eye(len(y), device=y.device, dtype=torch.bool)
        negative = y[:, None] != y[None, :]
        anchors = positive.any(-1) & negative.any(-1)
        if anchors.any():
            hardest_pos = distances.masked_fill(~positive, -torch.inf).max(-1).values
            hardest_neg = distances.masked_fill(~negative, torch.inf).min(-1).values
            triplet = F.relu(hardest_pos[anchors] - hardest_neg[anchors] + self.triplet_margin).mean()
        else:
            triplet = embeddings.sum()*0
        return self.weights['idcls']*ce + self.weights['arcface']*arc + self.weights['triplet']*triplet, {'idcls': ce, 'arcface': arc, 'triplet': triplet,
                                      'anchors': int(anchors.sum())}
