"""Bootstrap initialization/loading and offline cache provenance; no fake trained artifacts."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from .upstream import official_weights,build_matcher
from .mot_data import sha256
from .matcher import IdentityMatcher,TrackIdentity
from .reliability_cache import CacheRecord,labels_from_assignment


def load_bootstrap_checkpoint(tracker,path,trained=False):
    path=Path(path)
    if not trained:
        tracker.detector.load_state_dict(official_weights(path),strict=True)
        return {'checkpoint_sha256':sha256(path),'source':str(path.resolve()),'trained_bootstrap':False,
                'scope':'official_detector_initialization_only_random_tracker_heads',
                'initialization_seed':torch.initial_seed()}
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('stage')!='S0_BOOTSTRAP' or payload.get('synthetic',True):
        raise ValueError('Not a declared real S0 bootstrap artifact')
    provenance=payload.get('training_provenance',{})
    if not provenance.get('code_commit') or len(provenance.get('manifest_sha256',''))!=64 or provenance.get('optimizer_steps',0)<=0:
        raise ValueError('Missing bootstrap training provenance')
    tracker.load_state_dict(payload['tracker_state_dict'],strict=True)
    return {'checkpoint_sha256':sha256(path),'source':str(path.resolve()),'trained_bootstrap':True,
            'scope':'declared_S0_checkpoint_loaded_strictly_not_independently_verified_training',
            'training_provenance':provenance}


def state_sha256(module):
    digest=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def identity_label_audit(labels):
    values=list(labels)
    valid=[v for v in values if v['valid_mask']]
    total=len(values)
    return {'total':total,'supervisable':len(valid),'q_id_1':sum(v['q_id']==1 for v in valid),
            'q_id_0':sum(v['q_id']==0 for v in valid),
            'unmatched':sum(v.get('assigned_gt_index') is None for v in values),
            'unsupervisable':total-len(valid),
            'q_id_1_ratio_among_supervisable':None if not valid else sum(v['q_id']==1 for v in valid)/len(valid),
            'q_id_0_ratio_among_supervisable':None if not valid else sum(v['q_id']==0 for v in valid)/len(valid),
            'unmatched_ratio':None if not total else sum(v.get('assigned_gt_index') is None for v in values)/total,
            'unsupervisable_ratio':None if not total else (total-len(valid))/total,
            'interpretation':'track_priority_assignments_constrain_q_id;not_independent_visual_identity_accuracy'}


class HistoricalCacheCollector:
    """Consume GT only AFTER model forward; query history inputs are t-1 states.

    Initialized tracker outputs can only be exported as diagnostic artifacts.
    Future outcomes, assignments and GT identities never enter runtime State.
    """
    def __init__(self,identities,checkpoint_provenance,manifest_sha256,code_commit,synthetic,initial_state_sha256):
        self.identities=identities
        self.provenance=dict(checkpoint_provenance,manifest_sha256=manifest_sha256,code_commit=code_commit,
                             synthetic=synthetic,initial_tracker_state_sha256=initial_state_sha256)
        self.synthetic=synthetic
        self.sidecar={}
        self.records=[]
        self.labels=[]
        self.last_frame=None
        self.sequence=None

    @torch.no_grad()
    def collect(self,result,target,dataset,sequence,frame,partition='train'):
        if partition!='train':raise ValueError('Reliability cache is TRAIN-only')
        if self.sequence is not None and self.sequence!=(dataset,sequence):raise ValueError('Reset collector at sequence boundary')
        if self.last_frame is not None and frame!=self.last_frame+1:raise ValueError('Cache outcomes require adjacent frames')
        self.sequence=(dataset,sequence)
        k=result.stats['detection']
        slots=[TrackIdentity(k+i,s.track_id,frame-s.age,self.sidecar.get(s.track_id)) for i,s in enumerate(result.entry)]
        assignment=IdentityMatcher(build_matcher(),k,[slots])(result.original_outputs,[target])[0]
        historical={k+i:self.sidecar.get(s.track_id) for i,s in enumerate(result.entry)}
        # Query-level Ignore applies only to unmatched background. Main positive GT wins.
        # Original outputs and persistent states are original-image normalized cxcywh.
        from .audit_proposals import centers_in_regions
        canonical_boxes=target.get('original_boxes',target['boxes'])
        ignore=target.get('ignore',torch.zeros(len(canonical_boxes),dtype=torch.bool,device=canonical_boxes.device))
        positive=set(int(q) for q in assignment[0])
        contained=centers_in_regions(result.original_outputs['pred_boxes'][0],canonical_boxes[ignore])
        ignored_queries={q for q in historical if bool(contained[q]) and q not in positive}
        self.last_query_ignore=dict(ignored_queries=sorted(ignored_queries),positive_queries=sorted(positive))
        labels=labels_from_assignment({name:value[0] for name,value in result.original_outputs.items()},target,historical,assignment,
                                     ignored_queries=ignored_queries)
        mapping={int(q):int(g) for q,g in zip(*assignment)}
        for i,state in enumerate(result.entry):
            query=k+i
            label=labels[query]
            gt=mapping.get(query)
            label=dict(label,assigned_gt_index=gt)
            self.labels.append(label)
            key=historical[query]
            matched=None if gt is None else target['train_keys'][gt]
            record=CacheRecord(self.provenance['checkpoint_sha256'],dataset,sequence,partition,frame-1,frame,
                state.track_id,self.identities.get(key),float(state.last_conf),state.age,
                state.stored_box.tolist(),state.kalman_mean[:4].tolist(),state.q.detach().tolist(),
                result.original_outputs['pred_boxes'][0,query].tolist(),
                float(result.original_outputs['pred_logits'][0,query,0].sigmoid()),
                self.identities.get(matched),None if gt is None else target['boxes'][gt].tolist(),
                label['q_loc'],label['q_conf'],label['q_id'],label['y_rel'],label['valid_mask'],
                self.provenance['manifest_sha256'],self.provenance['code_commit'],42)
            record.validate()
            self.records.append(dict(asdict(record),assigned_gt_index=gt,source_query_index=query,
                                     cache_kind=self.kind))
        for state in result.emitted:
            if state.track_id not in self.sidecar:
                gt=mapping.get(result.source_queries[state.track_id])
                self.sidecar[state.track_id]=None if gt is None else target['train_keys'][gt]
        expired={event[1] for event in result.stats.get('events',[]) if event[0] in ('expire','invalid_delete','invalid_prior_delete')}
        kept=({s.track_id for s in result.emitted}|{s.track_id for s in result.entry})-expired
        self.sidecar={key:value for key,value in self.sidecar.items() if key in kept}
        self.last_frame=frame

    @property
    def kind(self):
        if self.synthetic or not self.provenance['trained_bootstrap']:
            return 'INITIALIZED_OR_SYNTHETIC_DIAGNOSTIC_NOT_RELIABILITY_TRAINING_CACHE'
        return 'DECLARED_TRAINED_BOOTSTRAP_REAL_TRAIN_CACHE'

    def export(self,directory,training_cache=False):
        if training_cache and self.kind!='DECLARED_TRAINED_BOOTSTRAP_REAL_TRAIN_CACHE':
            raise ValueError('Untrained/synthetic output cannot be exported as real reliability training cache')
        directory=Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        name='reliability_train' if training_cache else 'interface_diagnostic'
        with (directory/f'{name}.jsonl').open('x') as stream:
            for record in self.records:stream.write(json.dumps(record,allow_nan=False)+'\n')
        with (directory/f'{name}.provenance.json').open('x') as stream:
            json.dump(dict(self.provenance,cache_kind=self.kind,record_count=len(self.records),
                           identity_audit=identity_label_audit(self.labels)),stream,indent=2,allow_nan=False)
