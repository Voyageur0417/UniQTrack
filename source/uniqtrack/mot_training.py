"""Bounded three-image training graph, train-only identity sidecar and explicit diagnostics."""
from dataclasses import replace
import torch
from .matcher import IdentityMatcher,TrackIdentity,identity_targets
from .upstream import build_criterion,reconstruction_config
from .reid import ReIDCriterion
from .persistent_writer import quality_descriptors,quality_loss
from .track_state import TrackState
from .three_frame_trainer import three_frame_objective,set_reid_epoch


class IgnoreRegionTrainingBlocker(RuntimeError):pass


def device_target(target,device):
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in target.items()}


def train_target(target):
    # Official VFL has no ignore-query mask. Do NOT silently train ignored regions as background.
    if bool(target['ignore'].any()):
        raise IgnoreRegionTrainingBlocker('Ignored GT retained, but official criterion lacks ignore-query masking; '
                                         'supervised image smoke for this clip is BLOCKED pending review')
    return target


class ThreeImageTrainer:
    def __init__(self,tracker,identities,epoch=4,bootstrap=False,reid_batching=False,ignore_mask=False,diagnostics=False):
        self.tracker=tracker
        self.identities=identities
        self.reid_loss=ReIDCriterion(max(1,len(identities))).to(next(tracker.parameters()).device)
        self.criterion=build_criterion().to(next(tracker.parameters()).device)
        self.epoch,self.bootstrap=epoch,bootstrap
        self.sidecar={}
        self.reid_batching=reid_batching  # Explicit opt-in; old/default objective unchanged.
        self.ignore_mask,self.diagnostics=ignore_mask,diagnostics
        self.ignore_criterion=None
        if ignore_mask:
            from .ignore_reference import OptionalIgnoreCriterion
            self.ignore_criterion=OptionalIgnoreCriterion(self.criterion,enabled=True,audit_overlap=diagnostics)
        # S0 learns its own query ReID head; S4 alone uses the epoch1-3 freeze.
        if bootstrap:tracker.reid.requires_grad_(True)
        else:set_reid_epoch(tracker.reid,epoch)

    def match(self,result,target,frame):
        k=result.stats['detection']
        slots=[TrackIdentity(k+i,s.track_id,frame-s.age,self.sidecar.get(s.track_id)) for i,s in enumerate(result.entry)]
        matcher=IdentityMatcher(self.criterion.matcher,k,[slots])
        return matcher,matcher(result.outputs,[target])[0]

    def update_sidecar(self,result,target,assignment):
        mapping={int(q):target['train_keys'][int(g)] for q,g in zip(*assignment)}
        for state in self.tracker.lifecycle.tracks:
            if state.track_id not in self.sidecar:
                self.sidecar[state.track_id]=mapping.get(result.source_queries.get(state.track_id))
        kept={s.track_id for s in self.tracker.lifecycle.tracks}
        self.sidecar={key:value for key,value in self.sidecar.items() if key in kept}

    def forced_fixture_write(self,result,assignment,frame):
        """Synthetic-only path eligibility; no confidence/route/NMS semantics claimed.

        Frame1 uses GT-assisted assignment to select MODEL-produced queries/boxes,
        never GT references. Later writes bypass discrete acceptance explicitly.
        The independent on-policy run is always reported separately.
        """
        runtime=self.tracker
        if frame==1:
            chosen=assignment[0].tolist()
            states=[]
            for index,query in enumerate(chosen,1):
                box=result.original_outputs['pred_boxes'][0,query].detach()
                mean,cov=runtime.lifecycle.kalman.initialize(box)
                states.append(TrackState(index,result.features[query],box,box,
                    result.original_outputs['pred_logits'][0,query,0].sigmoid().detach(),
                    result.embeddings[query],1,0,mean,cov))
            runtime.lifecycle.tracks=states
            runtime.lifecycle.next_id=len(states)+1
            result.source_queries={s.track_id:q for s,q in zip(states,chosen)}
        else:
            states=[]
            for i,old in enumerate(result.entry):
                query=result.stats['detection']+i
                box=result.original_outputs['pred_boxes'][0,query]
                conf=result.original_outputs['pred_logits'][0,query,0].sigmoid()
                current=result.embeddings[query]
                if self.bootstrap:q,e=result.features[query],current
                else:
                    desc=quality_descriptors(conf,box,old.kalman_mean[:4],current,old.appearance,result.reliability[i])
                    q,e,_,_=runtime.writer(result.features[query:query+1],old.q[None],current[None],old.appearance[None],desc[None])
                    q,e=q[0],e[0]
                mean,cov=runtime.lifecycle.kalman.update(old.kalman_mean,old.kalman_cov,box)
                states.append(replace(old,q=q,appearance=e,ref_box=box.detach(),stored_box=box.detach(),
                                      last_conf=conf.detach(),kalman_mean=mean,kalman_cov=cov,
                                      state='active',inactive_count=0,age=old.age+1))
            runtime.lifecycle.tracks=states
        result.stats['synthetic_forced_state_count']=len(runtime.lifecycle.tracks)

    def local_quality(self,result,target,assignment,*,raw_target):
        if self.bootstrap or not result.entry:return result.features.sum()*0,{}
        k=result.stats['detection']
        count=len(result.entry)
        boxes=result.original_outputs['pred_boxes'][0,k:]
        p=result.original_outputs['pred_logits'][0,k:,0].sigmoid()
        history=torch.stack([s.appearance for s in result.entry])
        desc=quality_descriptors(p,boxes,torch.stack([s.kalman_mean[:4] for s in result.entry]),
                                 result.embeddings[k:],history,result.reliability)
        foreground=torch.zeros(count,dtype=torch.bool,device=boxes.device)
        gt_boxes=torch.zeros_like(boxes)
        visibility=boxes.new_zeros(count)
        vis_valid=foreground.clone()
        for query,gt in zip(*assignment):
            if int(query)<k:continue
            index=int(query)-k
            foreground[index]=True
            gt_boxes[index]=target['original_boxes'][int(gt)]
            visibility[index]=target['visibility'][int(gt)]
            vis_valid[index]=target['visibility_valid'][int(gt)]
        # Decoder observations and persistent states above use original normalized
        # coordinates. Raw targets retain Ignore boxes, unlike the valid-GT view.
        from .geometry import xyxy
        ignore = raw_target['ignore']
        regions = raw_target['original_boxes'][ignore]
        eligible = torch.ones_like(foreground)
        if len(regions):
            edges = xyxy(regions)
            centers = boxes.detach()[:,None,:2]
            eligible = ~((centers>=edges[None,:,:2]) &
                         (centers<=edges[None,:,2:])).all(-1).any(-1)
            eligible[foreground] = True
        return quality_loss(desc,result.correction,foreground,boxes,gt_boxes,
                            eligible,foreground,visibility,vis_valid,
                            torch.ones_like(foreground))

    def __call__(self,clip,force_eligibility=False,detach_frame2=False):
        if len(clip)!=3 or [f['frame'] for f in clip]!=list(range(clip[0]['frame'],clip[0]['frame']+3)):
            raise ValueError('Exactly three adjacent frames required')
        if len({(f['dataset'],f['sequence'],f['partition']) for f in clip})!=1 or clip[0]['partition']!='train':
            raise ValueError('Clip must stay in one TRAIN sequence/partition')
        if clip[0]['view']!=clip[1]['view'] or clip[2]['view'].flip or clip[2]['view'].brightness!=1.:
            raise ValueError('Frames1/2 share view; frame3 must be original view')
        if force_eligibility and not all(f['synthetic'] for f in clip):raise ValueError('Forced fixtures forbid real data')
        from .mot_data import assert_training_frame
        for frame in clip:assert_training_frame(frame)
        device=next(self.tracker.parameters()).device
        raw_targets=[device_target(f['target'],device) for f in clip]
        if self.ignore_mask:
            from .ignore_reference import prepare_ignore_targets
            targets=prepare_ignore_targets(raw_targets).valid
        else:targets=[train_target(target) for target in raw_targets]
        self.tracker.train()
        self.tracker.lifecycle.reset()
        self.sidecar={}
        initial=getattr(self,'phase4_initial_context',None)
        if initial is not None:
            if initial['frame']!=clip[0]['frame']-1:raise ValueError('Causal context must precede clip')
            self.tracker.lifecycle.frame=initial['frame'];self.tracker.lifecycle.next_id=initial['next_id']
            self.tracker.lifecycle.tracks=[TrackState(**{k:v.to(device).clone() if isinstance(v,torch.Tensor) else v for k,v in row.items()}) for row in initial['states']]
            self.sidecar=dict(initial['sidecar'])
            self.phase4_anchors=dict(initial['anchors'])
        losses=[]
        records=[]
        state2=[]
        if self.reid_batching:
            from .reid_batching import CrossFrameReIDBatch
            reid_pool=CrossFrameReIDBatch(self.identities,window_frames=[f['frame'] for f in clip])
            self.reid_pool=reid_pool
        for index,(frame,target) in enumerate(zip(clip,targets),1):
            context=torch.no_grad() if index==1 else torch.enable_grad()
            with context:
                result=self.tracker.forward_frame(frame['image'][None].to(device),frame['view'],[target],
                    bootstrap=self.bootstrap,diagnostic_correction=force_eligibility and index>1 and not self.bootstrap)
                matcher,assignment=self.match(result,target,frame['frame'])
                audit=getattr(self,'assignment_audit',None)
                if audit is not None:
                    result.stats['assignment_geometry']=audit(result,target,assignment,self.sidecar)
                if index>1:
                    if self.ignore_mask:
                        detection=self.ignore_criterion(result.outputs,[raw_targets[index-1]],matcher=matcher)
                    else:
                        previous=self.criterion.matcher
                        try:
                            self.criterion.matcher=matcher
                            detection=self.criterion(result.outputs,[target])
                        finally:self.criterion.matcher=previous
                    source,destination=assignment
                    labels=identity_targets(target,destination,self.identities)
                    reid,terms=self.reid_loss(result.embeddings[source],labels)
                    if self.reid_batching:reid_pool.add(frame,result.embeddings,target,assignment,terms)
                    quality,quality_terms=self.local_quality(result,target,assignment,raw_target=raw_targets[index-1])
                    loss=sum(detection.values())+reid+reconstruction_config()['tracker_loss']['quality_weight']*quality
                    losses.append(loss)
                    result.stats.update(loss=float(loss.detach()),detector_losses={k:float(v.detach()) for k,v in detection.items()},
                        reid={k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in terms.items()},
                        quality={k:float(v.detach()) for k,v in quality_terms.items()})
                    if self.ignore_mask:result.stats['ignore_trace']=self.ignore_criterion.last_trace
                    if self.diagnostics:
                        from .training_diagnostics import main_loss_partition
                        result.stats['main_query_loss_partition']=main_loss_partition(
                            self.criterion,result.outputs,raw_targets[index-1],target,assignment,
                            result.stats['detection'],self.ignore_mask)
                if self.diagnostics:
                    result.stats.update(raw_GT_rows=len(raw_targets[index-1]['boxes']),
                        valid_person_rows=len(target['boxes']),ignore_rows=int(raw_targets[index-1]['ignore'].sum()))
                if force_eligibility:self.forced_fixture_write(result,assignment,index)
                self.update_sidecar(result,target,assignment)
            if index==1:
                self.tracker.lifecycle.tracks=[s.detached() for s in self.tracker.lifecycle.tracks]
            if index==2:
                state2=list(self.tracker.lifecycle.tracks)
                for state in state2:
                    if state.q.requires_grad:state.q.retain_grad()
                    if state.appearance.requires_grad:state.appearance.retain_grad()
                if detach_frame2:self.tracker.lifecycle.tracks=[s.detached() for s in state2]
            records.append(result.stats)
        self.tracker.lifecycle.tracks=[s.detached() for s in self.tracker.lifecycle.tracks]
        objective=three_frame_objective(*losses)
        if self.reid_batching:
            objective,pool_stats=reid_pool.finalize(objective,self.reid_loss)
            records[-1]['reid_batching']=pool_stats
        return objective,records,state2
