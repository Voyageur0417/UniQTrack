"""S0 diagnostic optimizer/checkpoint support. This is NOT full S0 pretraining."""
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn


def validate_pilot_config(config):
    if config['stage']!='S0_DIAGNOSTIC' or not config['bootstrap']:
        raise ValueError('Only diagnostic S0 is authorized')
    opt=config['optimizer']; execution=config['execution']; sched=config['scheduler']
    expected={'name':'AdamW','backbone_lr':1e-5,'other_lr':1e-4,'betas':[.9,.999],
              'weight_decay':1e-4,'bias_norm_decay':0.,'clip_norm':.1}
    if opt!=expected:raise ValueError('Optimizer differs from locked spec section8.1')
    if sched!={'reference_epochs':300,'decay_epoch':240,'gamma':.1}:
        raise ValueError('Scheduler differs from locked MOT17 specification')
    if execution['effective_batch_clips']!=4 or execution['micro_batch_clips']!=1 or execution['accumulation_clips']!=4:
        raise ValueError('Effective batch4 must be preserved via four real clips')
    if not 1<=execution['max_optimizer_steps']<=100 or execution['full_training']:
        raise ValueError('At most100 optimizer steps, never a full training run')
    if execution['train_side'] not in range(480,801,32) or execution['eval_side']!=640:
        raise ValueError('Image size outside locked specification')
    if len(config['training_clips'])!=4:raise ValueError('Exactly four fixed training clips required')
    if any(type(config[key]) is not bool for key in ['ignore_mask','reid_batching']):
        raise ValueError('Supervision switches must be explicit booleans')


def configure_s0(tracker):
    # Do not reset existing official backbone freezing.
    for name in ['response','reliability','interaction','writer']:
        getattr(tracker,name).requires_grad_(False)
    tracker.reid.requires_grad_(True)


def make_optimizer(tracker,reid_criterion,config,train_clip_count):
    validate_pilot_config(config)
    modules=dict(tracker.named_modules())
    named=list(tracker.named_parameters())+[('train_classifier.'+n,p) for n,p in reid_criterion.named_parameters()]
    groups={}; ownership=[]
    norm_types=(nn.BatchNorm1d,nn.BatchNorm2d,nn.BatchNorm3d,nn.LayerNorm,nn.GroupNorm,nn.InstanceNorm2d)
    seen=set()
    for name,p in named:
        if not p.requires_grad:continue
        if id(p) in seen:raise ValueError('Optimizer parameter duplicated')
        seen.add(id(p))
        owner=modules.get(name.rsplit('.',1)[0])
        no_decay=name.endswith('.bias') or isinstance(owner,norm_types)
        backbone=name.startswith('detector.backbone.')
        lr=config['optimizer']['backbone_lr' if backbone else 'other_lr']
        decay=0. if no_decay else config['optimizer']['weight_decay']
        groups.setdefault((lr,decay),[]).append(p)
        ownership.append({'name':name,'lr':lr,'weight_decay':decay,'numel':p.numel()})
    optimizer=torch.optim.AdamW([{'params':ps,'lr':lr,'weight_decay':decay} for (lr,decay),ps in groups.items()],
                               betas=tuple(config['optimizer']['betas']))
    # Reference epoch length from the full locked TRAIN manifest, NOT the repeated
    # four-clip overfit pool. No fictitious 25-step epoch or accelerated LR decay.
    steps_per_reference_epoch=math.ceil(train_clip_count/config['execution']['effective_batch_clips'])
    boundary=config['scheduler']['decay_epoch']*steps_per_reference_epoch
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda steps:1. if steps<boundary else config['scheduler']['gamma'])
    return optimizer,scheduler,ownership,{'steps_per_reference_epoch':steps_per_reference_epoch,
        'decay_at_optimizer_step':boundary,'pilot_reaches_decay':False}


def parameter_hash(named):
    h=hashlib.sha256()
    for name,p in sorted(named):
        h.update(name.encode());h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def gradient_summary(named):
    entries={}
    for name,p in named:
        grad=p.grad
        if grad is not None and not torch.isfinite(grad).all():raise FloatingPointError('Nonfinite gradient: '+name)
        entries[name]={'requires_grad':p.requires_grad,'state':'None' if grad is None else 'zero' if not grad.count_nonzero() else 'nonzero',
                       'norm':None if grad is None else float(grad.norm())}
    return {'none':sum(x['state']=='None' for x in entries.values()),
        'zero':sum(x['state']=='zero' for x in entries.values()),'nonzero':sum(x['state']=='nonzero' for x in entries.values()),
        'norm':sum(x['norm']**2 for x in entries.values() if x['norm'] is not None)**.5,'parameters':entries}


class StepLedger:
    """Reserve before update; crash ambiguity fails closed, never adds budget."""
    def __init__(self,path,maximum=100):
        if not 1<=maximum<=100:raise ValueError('Unauthorized step budget')
        self.path=Path(path);self.maximum=maximum
        rows=[json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []
        self.reserved=sum(r['event']=='reserved' for r in rows)
        self.committed=sum(r['event']=='committed' for r in rows)
        if self.reserved!=self.committed:raise RuntimeError('Ambiguous optimizer reservation; manual audit required')
        if self.reserved>maximum:raise RuntimeError('Existing ledger exceeds budget')
    def append(self,event,step):
        with self.path.open('a') as stream:
            stream.write(json.dumps({'event':event,'step':step})+'\n');stream.flush()
            import os
            os.fsync(stream.fileno())
    def reserve(self):
        if self.reserved!=self.committed or self.reserved>=self.maximum:raise RuntimeError('Step budget exhausted or pending')
        self.reserved+=1;self.append('reserved',self.reserved)
    def commit(self):
        if self.reserved!=self.committed+1:raise RuntimeError('No pending optimizer step')
        self.committed+=1;self.append('committed',self.committed)


def rng_state():
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],torch.from_numpy(n[1].copy().astype(np.int64)),n[2],n[3],n[4]],
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']);n=state['numpy']
    np.random.set_state((n[0],n[1].numpy().astype(np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


def save_diagnostic_checkpoint(path,tracker,reid_criterion,optimizer,scheduler,step,lock,code_commit):
    from .mot_data import sha256
    path=Path(path)
    payload={'stage':'S0_DIAGNOSTIC','formal_S0_pretraining_complete':False,'reliability_cache_authorized':False,
        'optimizer_steps':step,'tracker_state_dict':tracker.state_dict(),'reid_criterion':reid_criterion.state_dict(),
        'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'rng':rng_state(),
        'data_config_lock':lock,'code_commit':code_commit,'synthetic':False,'runtime_gt_sidecar_saved':False}
    with path.open('xb') as stream:torch.save(payload,stream)
    digest=sha256(path)
    with Path(str(path)+'.sha256.json').open('x') as stream:
        json.dump({'stage':'S0_DIAGNOSTIC','optimizer_steps':step,'sha256':digest,'code_commit':code_commit,
                   'formal_pretraining_complete':False,'reliability_cache_authorized':False},stream,indent=2)
    return digest


def load_diagnostic_checkpoint(path,tracker,reid_criterion,optimizer,scheduler,lock,expected_steps,restore_random=True):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('stage')!='S0_DIAGNOSTIC' or payload.get('reliability_cache_authorized') or payload.get('synthetic'):
        raise ValueError('Not an authorized diagnostic checkpoint')
    if payload['data_config_lock']!=lock or payload['optimizer_steps']!=expected_steps or not 0<=expected_steps<=100:
        raise ValueError('Manifest/config/input lock changed or checkpoint is stale relative to step ledger')
    tracker.load_state_dict(payload['tracker_state_dict'],strict=True)
    reid_criterion.load_state_dict(payload['reid_criterion'],strict=True)
    optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
    if restore_random:restore_rng(payload['rng'])
    return payload
