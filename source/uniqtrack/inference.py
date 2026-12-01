import torch
from torch import nn
from .config import CFG
from .dynamic_decoder import DynamicDecoder
from .interaction import SelectiveInteraction
from .lifecycle import Lifecycle, Observation
from .persistent_writer import QualityWriter
from .reid import ReIDHead
from .reliability import ReliabilityPredictor, route
from .response import ResponsePredictor, allocate


class UniQTrack(nn.Module):
    """P0 runtime assembly. Random predictor heads are NOT deployable pretrained weights."""
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.response = ResponsePredictor().requires_grad_(False)
        self.reliability = ReliabilityPredictor().freeze()
        self.interaction = SelectiveInteraction()
        self.writer = QualityWriter()
        self.reid = ReIDHead()
        self.lifecycle = Lifecycle(self.writer)

    def encode(self, image):
        aligned = []
        handles = [p.register_forward_hook(lambda m, args, out: aligned.append(out))
                   for p in self.detector.encoder.input_proj]
        try:
            features = self.detector.encoder(self.detector.backbone(image))
        finally:
            for handle in handles:
                handle.remove()
        return features, torch.cat([x.flatten(2).transpose(1, 2) for x in aligned], 1)[0]

    @torch.no_grad()
    def step(self, image, fixed_k=None, bootstrap=False):
        if self.training:
            raise RuntimeError('Runtime step requires eval(); use three-frame training API for gradients')
        entry = self.lifecycle.begin_frame()
        features, aligned = self.encode(image)
        rho, k = allocate(self.response(aligned))
        if bootstrap:
            k = CFG.kmax
        elif fixed_k is not None:
            if not CFG.kmin <= fixed_k <= CFG.kmax:
                raise ValueError('Fixed K outside locked bounds')
            k = fixed_k
        empty_q = aligned.new_empty((0, 256))
        empty_b = aligned.new_empty((0, 4))
        q = torch.stack([t.q for t in entry]) if entry else empty_q
        ref = torch.stack([t.ref_box for t in entry]) if entry else empty_b
        if entry:
            r = self.reliability(q, torch.stack([t.last_conf for t in entry]),
                                 q.new_tensor([t.age for t in entry]),
                                 torch.stack([t.kalman_mean[:4] for t in entry]),
                                 torch.stack([t.stored_box for t in entry]))
        else:
            r = aligned.new_empty(0)
        active = torch.tensor([t.state == 'active' for t in entry], device=q.device, dtype=torch.bool)
        if bootstrap:
            r = torch.ones_like(r)
        correction = route(r)[1] & active
        out, z, stats = DynamicDecoder(self.detector.decoder, self.interaction)(features, k, q, ref, correction)
        e = self.reid(z)
        # B: COCO person class index 0; MOT-specific class remapping deferred to reviewed trainer.
        p = out['pred_logits'][0, :, 0].sigmoid()
        boxes = out['pred_boxes'][0]
        obs = [Observation(z[i], boxes[i], p[i], e[i]) for i in range(len(z))]
        previous_writer = self.lifecycle.writer
        try:
            if bootstrap:
                self.lifecycle.writer = None
            emitted = self.lifecycle.finish_frame(obs[k:], obs[:k], r)
        finally:
            self.lifecycle.writer = previous_writer
        stats.update(entry_active=int(active.sum()), entry_inactive=len(entry)-int(active.sum()),
                     rho=rho, events=self.lifecycle.events)
        return emitted, stats
