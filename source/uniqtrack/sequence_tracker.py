"""Image-level tracker adapter; canonical original-image states, no GT in inference API."""
from dataclasses import dataclass
import torch
from .config import CFG
from .inference import UniQTrack
from .dynamic_decoder import DynamicDecoder
from .lifecycle import Observation
from .lifecycle_selector import LEGACY, apply_lifecycle
from .interaction_candidate import correction_mask
from .response import allocate


@dataclass
class FrameResult:
    outputs: dict
    original_outputs: dict
    features: torch.Tensor
    embeddings: torch.Tensor
    entry: tuple
    emitted: list
    reliability: torch.Tensor
    correction: torch.Tensor
    source_queries: dict
    stats: dict


class SequenceTracker(UniQTrack):
    """All persistent bbox/Kalman values are original-image normalized cxcywh.

    lifecycle_impl defaults to legacy. 'vectorized' is an explicit opt-in.

    Views only transform decoder references and decoded observations. Thus a
    frame2 flip never contaminates frame3 reference/covariance coordinates.
    """
    lifecycle_impl = LEGACY
    interaction_policy = 'off'
    interaction_budget_fn = None
    writer_mode = 'off'
    diagnostic_fixed_k = None

    def forward_frame(self,image,view,targets=None,bootstrap=False,diagnostic_correction=False):
        if diagnostic_correction and (not self.training or bootstrap):
            raise ValueError('Forced correction is training diagnostic only')
        if not self.training and targets is not None:raise ValueError('Inference cannot consume GT')
        if image.shape[0]!=1:raise ValueError('M3-A sequence adapter supports batch1')
        entry=self.lifecycle.begin_frame()
        features,aligned=self.encode(image)
        controls=getattr(self,'phase1_controls',None)
        if controls is not None:
            controls.validate()
            if bootstrap:raise ValueError('Phase1 controls and bootstrap must not be mixed')
            if self.training and controls.arbitration:raise ValueError('Arbitration is inference-only in Phase1')
        fixed_k=getattr(self,'diagnostic_fixed_k',None)
        if fixed_k is not None:
            if self.training or targets is not None:
                raise RuntimeError('diagnostic_fixed_k is eval-only, defaults to unset, and cannot read GT')
            if type(fixed_k) is not int or not CFG.kmin<=fixed_k<=CFG.kmax:
                raise ValueError('diagnostic_fixed_k must be an integer inside the locked bounds')
            rho,k,score_like_bootstrap=None,fixed_k,True
        elif controls is not None and controls.allocation=='fixed':
            rho,k,score_like_bootstrap=None,controls.fixed_k,False
        elif bootstrap:
            rho,k,score_like_bootstrap=None,500,True
        else:
            rho,k=allocate(self.response(aligned))
            score_like_bootstrap=False
        q=torch.stack([s.q for s in entry]) if entry else aligned.new_empty(0,256)
        ref=torch.stack([s.ref_box for s in entry]) if entry else aligned.new_empty(0,4)
        quality_control=getattr(self,'phase4_quality_control',False)
        if score_like_bootstrap or quality_control:r=aligned.new_ones(len(entry))
        elif entry:
            r=self.reliability(q,torch.stack([s.last_conf for s in entry]),q.new_tensor([s.age for s in entry]),
                               torch.stack([s.kalman_mean[:4] for s in entry]),torch.stack([s.stored_box for s in entry]))
        else:r=aligned.new_empty(0)
        active=torch.tensor([s.state=='active' for s in entry],device=q.device,dtype=torch.bool)
        if self.interaction_policy == 'budget':
            selector = self.interaction_budget_fn
            if not callable(selector):
                raise RuntimeError('Budget diagnostic requires interaction_budget_fn')
            correction = selector(entry, active)
            if tuple(correction.shape) != tuple(active.shape):
                raise RuntimeError('Budget mask does not align with the entry')
            correction = correction.to(device=active.device, dtype=torch.bool) & active
        else:
            correction=correction_mask(active, r, self.interaction_policy)
        if controls is not None:correction=controls.mask(active,r)
        if diagnostic_correction:correction=active
        out,z,stats=DynamicDecoder(self.detector.decoder,self.interaction)(
            features,k,q,view.boxes_to_view(ref),correction,targets)
        e=self.reid(z)
        boxes=view.boxes_to_original(out['pred_boxes'][0])
        p=out['pred_logits'][0,:,0].sigmoid()
        observations=[Observation(z[i],boxes[i],p[i],e[i]) for i in range(len(z))]
        mode=getattr(self,'writer_mode','off')
        if mode not in ('off','plain','confidence_proxy'):
            raise ValueError('Unknown writer mode')
        self.writer.quality_control={'off':'reliability','plain':'plain','confidence_proxy':'confidence_proxy'}[mode]
        previous_writer=self.lifecycle.writer
        try:
            if controls is None:
                self.lifecycle.observation_rejection=True
                self.lifecycle.identity_arbitration=False
            if controls is not None:
                self.lifecycle.observation_rejection=controls.observation_rejection
                self.lifecycle.identity_arbitration=controls.arbitration
                self.writer.quality_control='plain' if controls.writer=='plain' else 'reliability'
                if controls.writer=='bypass':self.lifecycle.writer=None
            if score_like_bootstrap and mode=='off':self.lifecycle.writer=None
            emitted=apply_lifecycle(self.lifecycle, observations[k:], observations[:k], r, self.lifecycle_impl)
        finally:self.lifecycle.writer=previous_writer
        source={s.track_id:k+i for i,s in enumerate(entry)}
        for i,j in getattr(self.lifecycle,'handoffs',{}).items():source[entry[i].track_id]=j
        birth_by_feature={id(o.feature):i for i,o in enumerate(observations[:k])}
        for s in emitted:
            if s.track_id not in source:source[s.track_id]=birth_by_feature[id(s.q)]
        original={'pred_logits':out['pred_logits'],'pred_boxes':boxes[None]}
        stats.update(entry_active=int(active.sum()),entry_inactive=len(entry)-int(active.sum()),rho=rho,
                     post_active=sum(s.state=='active' for s in self.lifecycle.tracks),
                     post_inactive=sum(s.state=='inactive' for s in self.lifecycle.tracks),
                     emitted_ids=[s.track_id for s in emitted],events=list(self.lifecycle.events),
                     bootstrap=bootstrap,diagnostic_fixed_k=fixed_k,
                     diagnostic_forced_correction=diagnostic_correction,
                     interaction_policy=self.interaction_policy,
                     interaction_writeback=getattr(self.interaction, 'writeback', 'full'),
                     writer_mode=mode,
                     box_state_basis='original_normalized_cxcywh',
                     entry_q_requires_grad=[s.q.requires_grad for s in entry],
                     entry_appearance_requires_grad=[s.appearance.requires_grad for s in entry],
                     reference_original=ref.detach().tolist(),reference_decoder_view=view.boxes_to_view(ref).detach().tolist(),
                     view_flip=view.flip,view_brightness=view.brightness)
        assert stats['processed']==k+stats['entry_active']+stats['entry_inactive']
        assert stats['actual_decoder_length']==stats['processed']+stats['dn']
        if not torch.isfinite(boxes).all() or not torch.isfinite(out['pred_logits']).all():
            raise FloatingPointError('Nonfinite decoder output')
        # Loss eligibility is separate from interaction execution in this bounded diagnostic.
        # No predictor is queried and no GT is used to select an online state.
        if quality_control:
            correction=active
            stats['phase4_control']='fixedK500_constant1_no_interaction_no_rejection_quality_writer'
        return FrameResult(out,original,z,e,entry,emitted,r,correction,source,stats)

    @torch.no_grad()
    def infer_frame(self,image,view,bootstrap=False):
        if self.training:raise RuntimeError('Inference requires eval()')
        return self.forward_frame(image,view,bootstrap=bootstrap)
