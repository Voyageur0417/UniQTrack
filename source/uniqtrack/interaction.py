import torch
from torch import nn
from .config import CFG


class SelectiveInteraction(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_detection = nn.MultiheadAttention(CFG.hidden, CFG.heads, dropout=0, batch_first=True)
        self.to_track = nn.MultiheadAttention(CFG.hidden, CFG.heads, dropout=0, batch_first=True)
        self.det_gate = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1), nn.Sigmoid())
        self.track_gate = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1), nn.Sigmoid())
        self.det_norm = nn.LayerNorm(256)
        self.track_norm = nn.LayerNorm(256)
        self.writeback = 'full'

    def forward(self, detection, tracks, correction, det_pos=None, track_pos=None):
        """One image [N,256]; only selected corrections participate. Both read originals.

        B: standard DETR Q/K positional addition, original content as V.
        """
        indices = torch.where(correction)[0]
        if indices.numel() == 0:
            return detection, tracks
        c = tracks[indices]
        dp = detection if det_pos is None else detection + det_pos
        cp = c if track_pos is None else c + track_pos[indices]
        hd = self.to_detection(dp[None], cp[None], c[None], need_weights=False)[0][0]
        hc = self.to_track(cp[None], dp[None], detection[None], need_weights=False)[0][0]
        dnew = self.det_norm(detection + self.det_gate(torch.cat((detection, hd), -1)) * hd)
        cnew = self.track_norm(c + self.track_gate(torch.cat((c, hc), -1)) * hc)
        if self.writeback == 'full':
            return dnew, tracks.index_copy(0, indices, cnew)
        if self.writeback == 'track':
            return detection, tracks.index_copy(0, indices, cnew)
        if self.writeback == 'detection':
            return dnew, tracks
        raise ValueError('Interaction writeback must be full, track, or detection')
