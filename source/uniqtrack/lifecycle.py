from dataclasses import dataclass, replace
import torch
from torch.nn import functional as F
from .config import CFG
from .geometry import iou, nms, valid_boxes
from .kalman import Kalman
from .track_state import TrackState
from .persistent_writer import quality_descriptors


@dataclass
class Observation:
    feature: torch.Tensor
    box: torch.Tensor
    confidence: torch.Tensor
    appearance: torch.Tensor

    def valid(self):
        return (bool(valid_boxes(self.box)) and
                all(bool(torch.isfinite(x).all()) for x in vars(self).values()))


class Lifecycle:
    def __init__(self, writer=None):
        self.writer = writer  # None is precisely the B bootstrap writer.
        self.kalman = Kalman()
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.frame = 0
        self.pending = False

    def begin_frame(self):
        if self.pending:
            raise RuntimeError('A frame may be opened/committed only once')
        self.frame += 1
        entry, self.events = [], []
        for state in self.tracks:
            if not state.valid():
                self.events.append(('invalid_delete', state.track_id))
                continue
            mean, covariance = self.kalman.predict(state.kalman_mean, state.kalman_cov)
            predicted = replace(state, kalman_mean=mean, kalman_cov=covariance)
            if predicted.valid():
                entry.append(predicted)
            else:
                self.events.append(('invalid_prior_delete', state.track_id))
        self.entry = entry
        self.pending = True
        return tuple(entry)

    def finish_frame(self, observations, detections, reliability):
        if not self.pending:
            raise RuntimeError('Missing entry snapshot or duplicate frame commit')
        if len(observations) != len(self.entry) or len(reliability) != len(self.entry):
            raise ValueError('Observations and reliability must align with entry snapshot')
        self.handoffs={}
        if getattr(self,'identity_arbitration',False):
            from .phase1_arbitration import arbitrate
            arbitrate(self,observations,detections,reliability)
            observations=list(observations)
            for i,j in self.handoffs.items():observations[i]=detections[j]
        candidates, low = [], set()
        with torch.no_grad():
            for i, (state, obs) in enumerate(zip(self.entry, observations)):
                if (getattr(self,'observation_rejection',True) and i not in self.handoffs
                    and state.state == 'active' and float(reliability[i]) < CFG.reliability_low):
                    low.add(i)
                elif obs.valid() and float(obs.confidence) >= CFG.confidence:
                    candidates.append(i)
            if candidates:
                boxes = torch.stack([observations[i].box for i in candidates])
                confs = torch.stack([observations[i].confidence for i in candidates])
                keys = [self.entry[i].track_id for i in candidates]
                accepted = {candidates[j] for j in nms(boxes, confs, keys, CFG.track_nms)}
            else:
                accepted = set()
        retained, emitted = [], []
        for i, (state, obs) in enumerate(zip(self.entry, observations)):
            if i in accepted:
                if i in self.handoffs:
                    q,e=state.q,state.appearance
                    self.events.append(('identity_handoff',state.track_id))
                elif self.writer is None:
                    q, e = obs.feature, F.normalize(obs.appearance, dim=-1, eps=CFG.eps)
                else:
                    desc = quality_descriptors(obs.confidence, obs.box, state.kalman_mean[:4],
                                               obs.appearance, state.appearance, reliability[i])
                    q, e, gate, _appearance_gate = self.writer(
                        obs.feature[None], state.q[None], obs.appearance[None], state.appearance[None], desc[None])
                    q, e = q[0], e[0]
                    if getattr(self, 'write_log', None) is not None:
                        self.write_log.append({
                            'frame': self.frame, 'id': state.track_id, 'age': int(state.age) + 1,
                            'gate': float(gate.detach().float().mean()),
                            'delta': float((q.detach() - state.q.detach()).float().norm()),
                            'conf': float(obs.confidence.detach()),
                        })
                mean, covariance = self.kalman.update(state.kalman_mean, state.kalman_cov, obs.box)
                updated = replace(state, q=q, appearance=e, ref_box=obs.box.detach(),
                                  stored_box=obs.box.detach(), last_conf=obs.confidence.detach(),
                                  kalman_mean=mean, kalman_cov=covariance, state='active',
                                  inactive_count=0, age=state.age+1)
                self.events.append(('recover' if state.state == 'inactive' else 'accept', state.track_id))
                emitted.append(updated)
            else:
                count = state.inactive_count+1
                reason = 'route_low' if i in low else ('retention_failure' if state.state == 'active' else 'inactive')
                self.events.append((reason, state.track_id))
                if count > getattr(self,'retention',CFG.retention):
                    self.events.append(('expire', state.track_id))
                    continue
                updated = replace(state, state='inactive', inactive_count=count, age=state.age+1)
            retained.append(updated)
        with torch.no_grad():
            candidates = [i for i, o in enumerate(detections) if o.valid() and float(o.confidence) >= CFG.confidence]
            if candidates:
                kept = nms(torch.stack([detections[i].box for i in candidates]),
                           torch.stack([detections[i].confidence for i in candidates]), candidates, CFG.det_nms)
                births = [candidates[j] for j in kept if all(
                    float(iou(detections[candidates[j]].box, t.stored_box)) <= CFG.det_nms for t in emitted)]
            else:
                births = []
        for i in births:
            o = detections[i]
            mean, covariance = self.kalman.initialize(o.box)
            state = TrackState(self.next_id, o.feature, o.box.detach(), o.box.detach(),
                               o.confidence.detach(), F.normalize(o.appearance, dim=-1, eps=CFG.eps),
                               1, 0, mean, covariance)
            self.next_id += 1
            retained.append(state)
            emitted.append(state)
            self.events.append(('birth', state.track_id))
        self.tracks = retained
        self.pending = False
        self.entry = []  # No deleted or stale history retained for subsequent decoder use.
        return emitted
