"""Independent inference interventions; never silently changes predictor values."""
from dataclasses import dataclass
import torch
@dataclass(frozen=True)
class Controls:
    allocation:str='fixed'
    fixed_k:int=500
    interaction:str='selective'
    observation_rejection:bool=True
    writer:str='quality'
    arbitration:bool=False
    experiment_kind:str='INFERENCE_INTERVENTION'
    def validate(self):
        if self.allocation not in ('fixed','adaptive') or not 50<=self.fixed_k<=500:raise ValueError('Allocation')
        if self.interaction not in ('none','selective','all') or self.writer not in ('quality','plain','bypass'):raise ValueError('Policy')
        if self.experiment_kind not in ('TRAINED_ABLATION','INFERENCE_INTERVENTION'):raise ValueError('Experiment kind')
    def mask(self,active,r):
        if self.interaction=='none':return torch.zeros_like(active)
        if self.interaction=='all':return active.clone()
        return active & (r>=.2)&(r<.7)
