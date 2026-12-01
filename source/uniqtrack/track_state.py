from dataclasses import dataclass, replace
import torch
from .geometry import valid_boxes


@dataclass
class TrackState:
    track_id: int
    q: torch.Tensor
    ref_box: torch.Tensor
    stored_box: torch.Tensor
    last_conf: torch.Tensor
    appearance: torch.Tensor
    age: int
    inactive_count: int
    kalman_mean: torch.Tensor
    kalman_cov: torch.Tensor
    state: str = 'active'

    def valid(self):
        tensors = (self.q, self.ref_box, self.stored_box, self.last_conf,
                   self.appearance, self.kalman_mean, self.kalman_cov)
        return (self.state in ('active', 'inactive') and
                all(bool(torch.isfinite(x).all()) for x in tensors) and
                all(bool(valid_boxes(x)) for x in (self.ref_box, self.stored_box, self.kalman_mean[:4])))

    def detached(self):
        return replace(self, **{key: value.detach() for key, value in vars(self).items()
                                if isinstance(value, torch.Tensor)})
