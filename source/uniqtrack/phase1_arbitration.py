"""Conservative opt-in identity handoff. Fixed research controls, not calibrated."""
import torch
from .geometry import iou
from .config import CFG
@torch.no_grad()
def arbitrate(lifecycle, observations, detections, reliability):
    edges=[];audit=[]
    for i,s in enumerate(lifecycle.entry):
        eligible=(s.state=='active' and float(reliability[i])<CFG.reliability_low) or (s.state=='inactive' and s.inactive_count<=3)
        if not eligible:continue
        for j,d in enumerate(detections):
            if not d.valid() or float(d.confidence)<CFG.confidence:continue
            geom=min(float(iou(d.box,s.kalman_mean[:4])),float(iou(d.box,s.stored_box)))
            norm=float(s.appearance.norm()*d.appearance.norm())
            cosine=float(torch.nn.functional.cosine_similarity(s.appearance,d.appearance,dim=0)) if norm>1e-8 else -1.
            audit.append(dict(track=s.track_id,det=j,iou=geom,cosine=cosine))
            if geom>=.8 and cosine>=.9:edges.append((i,j))
    selected=[(i,j) for i,j in edges if sum(a==i for a,b in edges)==1 and sum(b==j for a,b in edges)==1]
    lifecycle.handoffs=dict(selected);lifecycle.arbitration_log=audit
    return lifecycle.handoffs
