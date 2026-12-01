"""Isolated M3-A-R5 S0 diagnostic entry. This is not paper-complete S0.

The legacy 100-step validator and ledger stay untouched. Nothing here calls
optimizer.step unless authorized_optimizer_step is entered with both locks open.
"""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import torch
from torch import nn

from .bootstrap_optimization import configure_s0, parameter_hash, rng_state, restore_rng
from .mot_data import sha256

REQUIRED_DEVIATIONS = {
    'single_gpu_not_ddp',
    'accumulation_not_physical_batch4',
    'flip_brightness_not_full_augmentation',
    'reid_from_first_step_not_10epoch_warmup',
    'not_paper_complete_s0',
}
OPTIMIZATION_SEQUENCES = (
    'MOT17-02-FRCNN', 'MOT17-04-FRCNN', 'MOT17-05-FRCNN',
    'MOT17-10-FRCNN', 'MOT17-11-FRCNN')
HELDOUT_SEQUENCES = ('MOT17-09-FRCNN', 'MOT17-13-FRCNN')
DECODER_AUX = tuple(f'aux_{i}' for i in range(5))
ENCODER_AUX = 'aux_5'
METRIC_KEYS = (
    'tp', 'fp', 'fn', 'detection_query_fp', 'track_query_fp', 'continuous_accept',
    'retention_failure', 'duplicate_birth', 'new_target_first_frame_hits',
    'new_target_first_frame_total', 'adjacent_same_online_id', 'adjacent_changed_online_id')


def file_sha256(path):
    return sha256(path)


def load_json(path):
    return json.loads(Path(path).read_text())


def scene_parts(sequence):
    dataset, scene, detector = sequence.split('-')
    if not scene.isdigit() or not detector:
        raise ValueError('Sequence name is outside the MOT17 detector-variant pattern')
    return dataset, scene, detector


def validate_expanded_config(config):
    if config.get('stage') != 'S0_DIAGNOSTIC' or config.get('formal_S0_pretraining_complete') is not False:
        raise ValueError('Expanded entry must stay an incomplete S0_DIAGNOSTIC run')
    if config.get('reliability_cache_authorized') is not False or config.get('resume_old_diagnostic') is not False:
        raise ValueError('Diagnostic weights cannot authorize a reliability cache or resume the 100-step run')
    if config.get('bootstrap') is not True or config.get('ignore_mask') is not True or config.get('reid_batching') is not True:
        raise ValueError('Approved S0 bootstrap, Ignore mask and ReID batching must stay enabled')
    if type(config.get('authorized_to_execute')) is not bool:
        raise ValueError('Execution authorization must be an explicit boolean')
    deviations = config.get('diagnostic_deviations')
    if not isinstance(deviations, list):
        raise ValueError('Diagnostic deviations must be explicit')
    found = set()
    for item in deviations:
        if item.get('mark') != 'DIAGNOSTIC_DEVIATION' or not item.get('statement'):
            raise ValueError('Every engineering exception must be marked DIAGNOSTIC_DEVIATION')
        found.add(item.get('id'))
    if found != REQUIRED_DEVIATIONS:
        raise ValueError('Diagnostic deviation set does not match the locked M3-A-R5 exceptions')
    expected_opt = {'name': 'AdamW', 'backbone_lr': 1e-5, 'other_lr': 1e-4, 'betas': [.9, .999],
                     'weight_decay': 1e-4, 'bias_norm_decay': 0., 'clip_norm': .1}
    if config.get('optimizer') != expected_opt:
        raise ValueError('Optimizer differs from the locked S0 specification')
    sched = config.get('scheduler') or {}
    if sched.get('reference_pool_clips') != 1591 or sched.get('reference_effective_batch') != 4:
        raise ValueError('Scheduler reference pool is not the 1591-clip optimization pool')
    if sched.get('reference_steps_per_epoch') != math.ceil(1591 / 4) or sched.get('decay_epoch') != 240:
        raise ValueError('Scheduler epoch length is not ceil(1591/4) at decay epoch 240')
    if sched.get('decay_at_optimizer_step') != 240 * 398 or sched.get('gamma') != .1:
        raise ValueError('Learning-rate boundary is not step 95520')
    execution = config.get('execution') or {}
    if execution.get('max_optimizer_steps') != 300 or execution.get('full_training') is not False:
        raise ValueError('Budget must be exactly 300 diagnostic steps')
    if execution.get('checkpoints') != [0, 1, 50, 150, 300]:
        raise ValueError('Checkpoint steps must be 0, 1, 50, 150 and 300')
    if execution.get('evaluation_steps') != [0, 50, 150, 300]:
        raise ValueError('Internal evaluation steps must be 0, 50, 150 and 300')
    if execution.get('micro_batch_clips') != 1 or execution.get('accumulation_clips') != 4:
        raise ValueError('Diagnostic execution is microbatch 1 accumulated for 4 clips')
    if execution.get('physical_batch4_or_DDP') is not False or execution.get('physical_gpu_count') != 1:
        raise ValueError('Physical batch 4 and DDP are outside this diagnostic entry')
    if execution.get('train_side') != 480 or execution.get('eval_side') != 640 or execution.get('precision') != 'FP32':
        raise ValueError('Resolution or precision differs from the locked diagnostic entry')
    if execution.get('device') != 'cuda:0':
        raise ValueError('The prepared entry trains on cuda:0 only')
    if tuple(config.get('optimization_sequences', [])) != OPTIMIZATION_SEQUENCES:
        raise ValueError('Optimization sequences differ from the locked schedule')
    if tuple(config.get('heldout_TRAIN_sequences', [])) != HELDOUT_SEQUENCES:
        raise ValueError('Held-out sequences differ from MOT17-09 and MOT17-13')
    if config.get('identity_namespace_size') != 235:
        raise ValueError('Identity namespace must stay the 235 optimization identities')
    loss = config.get('loss') or {}
    if 'one-to-many' in json.dumps(loss) or loss.get('assignment') != 'unchanged_track_priority_remaining_det_Hungarian':
        raise ValueError('Assignment and official detection loss must stay unchanged')
    if config.get('initialization', {}).get('source') != 'official_coco_r50':
        raise ValueError('Initialization must be the official COCO RT-DETR-R50 checkpoint')
    return config


def assert_locked_files(config, root):
    root = Path(root)
    expected = {
        config['initialization']['checkpoint']: config['initialization']['sha256'],
        config['manifest']: config['manifest_sha256'],
        config['schedule']: config['schedule_sha256'],
        config['roles']: config['roles_sha256'],
        config['legacy_ledger']: config['legacy_ledger_sha256'],
        config['loss']['locked_config']: config['loss']['locked_config_sha256'],
    }
    actual = {}
    for relative, digest in expected.items():
        path = root / relative
        found = file_sha256(path)
        actual[relative] = found
        if found != digest:
            raise ValueError(f'Locked file changed: {relative}')
    init = (root / config['initialization']['checkpoint']).resolve()
    if any(part in config['initialization'].get('forbid_path_parts', []) for part in init.parts):
        raise ValueError('Official initialization path points at the legacy diagnostic run')
    return actual


def read_legacy_ledger(path, expected_sha, expected_committed=100):
    path = Path(path)
    digest = file_sha256(path)
    if digest != expected_sha:
        raise ValueError('Legacy 100-step ledger hash changed')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    reserved = sum(r['event'] == 'reserved' for r in rows)
    committed = sum(r['event'] == 'committed' for r in rows)
    if reserved != committed or committed != expected_committed:
        raise ValueError('Legacy ledger is no longer a closed 100-step journal')
    return {'sha256': digest, 'reserved': reserved, 'committed': committed, 'writable': False}


def assert_isolated_output(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Output escapes the project root')
    legacy = root / 'checkpoints' / 'm3ar3'
    ledger = (root / 'reports' / 'm3ar3' / 'pilot_002' / 'optimizer_ledger.jsonl').resolve()
    if path == ledger or path.is_relative_to(legacy) or path.is_relative_to(ledger.parent):
        raise ValueError('Refusing to write into the legacy 100-step run')
    return path


class ExpandedStepLedger:
    """300-step journal. A pending reservation fails closed and is never replayed."""

    def __init__(self, path, run_id, maximum=300):
        if maximum != 300 or not run_id:
            raise ValueError('Expanded ledger budget must be exactly 300 for one run id')
        self.path = Path(path)
        self.maximum = maximum
        self.run_id = run_id
        self.rows = []
        if self.path.exists():
            self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        self._validate()

    def _validate(self):
        reserved, committed, interrupted = [], [], []
        for row in self.rows:
            if row.get('run_id') != self.run_id or row.get('event') not in ('reserved', 'committed', 'interrupted'):
                raise RuntimeError('Ledger row belongs to another run or an unknown event')
            if row['event'] == 'reserved':
                reserved.append(row['step'])
            elif row['event'] == 'committed':
                committed.append(row['step'])
            else:
                interrupted.append(row)
        if reserved != list(range(1, len(reserved) + 1)) or committed != list(range(1, len(committed) + 1)):
            raise RuntimeError('Ledger steps are not a contiguous prefix')
        if not (len(committed) == len(reserved) or len(reserved) == len(committed) + 1):
            raise RuntimeError('Ledger reservation and commit counts diverged')
        if len(reserved) > self.maximum:
            raise RuntimeError('Ledger exceeds the 300-step budget')
        if interrupted:
            if len(interrupted) != 1 or len(reserved) != len(committed) + 1 or interrupted[0]['step'] != reserved[-1]:
                raise RuntimeError('Interrupted marker does not match the single pending reservation')
        self.reserved = len(reserved)
        self.committed = len(committed)
        self.interrupted = bool(interrupted)

    @property
    def pending(self):
        return self.reserved != self.committed

    def append(self, event, step, reason=None):
        row = {'event': event, 'step': step, 'run_id': self.run_id}
        if reason is not None:
            row['reason'] = reason
        with self.path.open('a') as stream:
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.rows.append(row)
        self._validate()

    def reserve(self):
        if self.pending or self.reserved >= self.maximum:
            raise RuntimeError('Step budget exhausted or a reservation is already pending')
        self.append('reserved', self.reserved + 1)

    def commit(self):
        if self.reserved != self.committed + 1:
            raise RuntimeError('No pending optimizer step')
        self.append('committed', self.reserved)

    def interrupt(self, reason):
        if not self.pending or self.interrupted:
            raise RuntimeError('Only one pending reservation can be marked interrupted')
        self.append('interrupted', self.reserved, reason=reason)


def reject_step_request(until_step, maximum=300):
    if type(until_step) is not int or not 0 <= until_step <= maximum:
        raise ValueError('Step request is outside the 300-step budget')
    return until_step


def clips_for_step(schedule, step):
    reject_step_request(step)
    if step == 0:
        raise ValueError('Step 0 has no optimizer clips')
    update = schedule['updates'][step - 1]
    if len(update) != 4 or len({item['sequence'] for item in update}) != 4:
        raise ValueError('Schedule step does not contain four distinct sequences')
    for item in update:
        if item['sequence'] in HELDOUT_SEQUENCES or item['sequence'] not in OPTIMIZATION_SEQUENCES:
            raise ValueError('Held-out or undeclared sequence cannot enter an optimizer update')
    return update


def make_expanded_optimizer(tracker, reid_criterion, config):
    validate_expanded_config(config)
    modules = dict(tracker.named_modules())
    named = list(tracker.named_parameters()) + [('train_classifier.' + n, p) for n, p in reid_criterion.named_parameters()]
    groups, ownership, seen = {}, [], set()
    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d)
    for name, parameter in named:
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError('Optimizer parameter duplicated')
        seen.add(id(parameter))
        owner = modules.get(name.rsplit('.', 1)[0])
        no_decay = name.endswith('.bias') or isinstance(owner, norm_types)
        backbone = name.startswith('detector.backbone.')
        lr = config['optimizer']['backbone_lr' if backbone else 'other_lr']
        decay = 0. if no_decay else config['optimizer']['weight_decay']
        groups.setdefault((lr, decay), []).append(parameter)
        ownership.append({'name': name, 'lr': lr, 'weight_decay': decay, 'numel': parameter.numel()})
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': lr, 'weight_decay': decay} for (lr, decay), params in groups.items()],
        betas=tuple(config['optimizer']['betas']))
    boundary = config['scheduler']['decay_at_optimizer_step']
    gamma = config['scheduler']['gamma']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda steps: 1. if steps < boundary else gamma)
    summary = {
        'parameter_tensors': len(ownership),
        'decay_at_optimizer_step': boundary,
        'pilot_reaches_decay': False,
        'physical_batch4': False,
        'ddp': False,
        'diagnostic_deviation': 'DIAGNOSTIC_DEVIATION',
    }
    return optimizer, scheduler, ownership, summary


def _as_index_list(value):
    if not isinstance(value, list):
        return None
    flat = []
    for item in value:
        if isinstance(item, list):
            flat.extend(item)
        elif isinstance(item, int):
            flat.append(item)
        else:
            return None
    return [int(i) for i in flat]


def _unknown(reason, normalizer=None):
    return {'status': 'UNKNOWN', 'reason': reason, 'detection_positives': 'UNKNOWN',
            'track_positives': 'UNKNOWN', 'normalizer_not_used_as_count': normalizer}


def _split_indices(indices, detection_queries):
    det = sum(q < detection_queries for q in indices)
    track = sum(q >= detection_queries for q in indices)
    return {'status': 'MEASURED', 'detection_positives': det, 'track_positives': track,
            'index_count': len(indices), 'positive_query_indices': indices}


def account_branch(branch, detection_queries):
    name = branch.get('branch', 'UNKNOWN')
    normalizer = branch.get('normalizer')
    indices = _as_index_list(branch.get('positive_queries')) if 'positive_queries' in branch else None
    if name.startswith('dn_'):
        if indices is None:
            return {'branch': name, 'family': 'dn', 'status': 'UNKNOWN',
                    'reason': 'DN positive indices were not retained', 'dn_positive_count': 'UNKNOWN',
                    'detection_positives': 'NOT_APPLICABLE', 'track_positives': 'NOT_APPLICABLE',
                    'normalizer_not_used_as_count': normalizer}
        return {'branch': name, 'family': 'dn', 'status': 'MEASURED', 'dn_positive_count': len(indices),
                'detection_positives': 'NOT_APPLICABLE', 'track_positives': 'NOT_APPLICABLE',
                'positive_query_indices': indices, 'normalizer_not_used_as_count': normalizer}
    if indices is None:
        result = _unknown('positive query indices were not retained', normalizer)
    elif detection_queries is None:
        result = _unknown('detection query count missing; indices were not guessed from a denominator', normalizer)
        result['index_count'] = len(indices)
    else:
        result = _split_indices(indices, detection_queries)
    if name == 'main':
        family = 'main'
    elif name in DECODER_AUX:
        family = 'decoder_auxiliary'
    elif name == ENCODER_AUX:
        family = 'encoder_auxiliary'
    else:
        family = 'UNKNOWN'
        if result.get('status') == 'MEASURED':
            result = _unknown('branch layout is outside main/aux_0-4/aux_5; counts were not reassigned')
            result['index_count'] = len(indices or [])
    result.update(branch=name, family=family)
    return result


def account_frame(stats):
    detection = stats.get('detection')
    trace = stats.get('ignore_trace')
    queries = {
        'detection_queries': detection if detection is not None else 'UNKNOWN',
        'retained_tracks': stats.get('retained_tracks', 'UNKNOWN'),
        'processed_queries': stats.get('processed', 'UNKNOWN'),
        'dn_queries': stats.get('dn', 'UNKNOWN'),
        'actual_decoder_length': stats.get('actual_decoder_length', 'UNKNOWN'),
    }
    if not trace:
        return {'status': 'UNKNOWN', 'reason': 'per-query assignment trace is absent', 'queries': queries, 'branches': []}
    branches = [account_branch(branch, detection) for branch in trace]
    names = [b['branch'] for b in branches]
    layout = 'LOCKED_MAIN_5DECODER_1ENCODER_DN' if 'main' in names and all(n in names for n in DECODER_AUX) and ENCODER_AUX in names else 'UNKNOWN'
    return {'status': 'TRACE_PRESENT', 'layout': layout, 'queries': queries, 'branches': branches,
            'main_ratio': _main_ratio(branches)}


def _main_ratio(branches):
    main = next((b for b in branches if b['branch'] == 'main'), None)
    if main is None or main.get('status') != 'MEASURED':
        return {'status': 'UNKNOWN', 'track_fraction': 'UNKNOWN', 'detection_fraction': 'UNKNOWN'}
    det, track = main['detection_positives'], main['track_positives']
    total = det + track
    if total == 0:
        return {'status': 'MEASURED', 'detection_positives': 0, 'track_positives': 0,
                'detection_fraction': None, 'track_fraction': None}
    return {'status': 'MEASURED', 'detection_positives': det, 'track_positives': track,
            'detection_fraction': det / total, 'track_fraction': track / total}


def backward_clip(loss, accumulation=4):
    if accumulation != 4:
        raise ValueError('Diagnostic accumulation requires four real clips')
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss before backward')
    (loss / accumulation).backward()
    return float(loss.detach())


def backward_accumulation(losses, accumulation=4):
    if len(losses) != accumulation:
        raise ValueError('Diagnostic accumulation requires exactly four real clip losses')
    values = [backward_clip(loss, accumulation) for loss in losses]
    return sum(values) / accumulation


def authorized_optimizer_step(optimizer, scheduler, ledger, config, cli_authorized):
    if config.get('authorized_to_execute') is not True or cli_authorized is not True:
        raise RuntimeError('optimizer.step refused: M3-A-R5 execution is not authorized')
    reject_step_request(ledger.committed + 1)
    ledger.reserve()
    try:
        optimizer.step()
        scheduler.step()
        ledger.commit()
    except Exception as exc:
        if ledger.pending and not ledger.interrupted:
            ledger.interrupt(type(exc).__name__)
        raise


def positive_identity_keys(record, frame):
    from .identity_policy import valid_raw_identity
    keys = set()
    for row in record['rows'].get(frame, []):
        if valid_raw_identity(record['entry']['dataset'],row[1]) and row[6] != 0 and row[7] == 1:
            keys.add((record['entry']['dataset'], record['entry']['sequence'], int(row[1])))
    return keys


def classify_gt_presence(record, start, end):
    seen, previous = set(), set()
    frames = {}
    for frame in range(start, end + 1):
        current = positive_identity_keys(record, frame)
        frames[frame] = {
            'initial': set() if frame != start else set(current),
            'new': set() if frame == start else current - seen,
            'continuous': current & previous,
            'reappeared': set() if frame == start else (current & seen) - previous,
        }
        seen |= current
        previous = current
    return frames


def score_internal_diagnostic(frames):
    totals = {key: 0 for key in METRIC_KEYS}
    for frame in frames:
        missing = [key for key in METRIC_KEYS if key not in frame]
        if missing:
            raise ValueError('Internal diagnostic frame is missing ' + ','.join(missing))
        for key in METRIC_KEYS:
            totals[key] += int(frame[key])
    tp, fp, fn = totals['tp'], totals['fp'], totals['fn']
    same, changed = totals['adjacent_same_online_id'], totals['adjacent_changed_online_id']
    return {
        **totals,
        'precision': None if tp + fp == 0 else tp / (tp + fp),
        'recall': None if tp + fn == 0 else tp / (tp + fn),
        'adjacent_same_online_id_ratio': None if same + changed == 0 else same / (same + changed),
        'internal_diagnostic_not_MOTChallenge': True,
        'formal_HOTA_MOTA_IDF1': False,
        'loss_drop_or_accept_increase_is_not_sufficient': True,
    }


def validate_evaluation_protocol(config, dataset):
    evaluation = config['evaluation']
    if evaluation.get('formal_MOT_metrics') is not False or evaluation.get('label') != 'INTERNAL_DIAGNOSTIC_NOT_MOTCHALLENGE':
        raise ValueError('Evaluation must stay an internal diagnostic')
    segments = list(evaluation['heldout_segments']) + list(evaluation['optimization_role_audit_segments'])
    by_name = {record['entry']['sequence']: record for record in dataset.sequences}
    counts = {'heldout_TRAIN_validation': 0, 'optimization_audit': 0}
    for segment in segments:
        record = by_name[segment['sequence']]
        start, end = segment['start'], segment['end']
        spans = record['entry']['ranges']
        if not any(span['partition'] == 'train' and span['start'] <= start <= end <= span['end'] for span in spans):
            raise ValueError('Evaluation segment leaves the TRAIN partition')
        role = segment['role']
        if role == 'heldout_TRAIN_validation' and segment['sequence'] not in HELDOUT_SEQUENCES:
            raise ValueError('Held-out evaluation contains an optimization sequence')
        if role == 'optimization_audit' and segment['sequence'] not in OPTIMIZATION_SEQUENCES:
            raise ValueError('Optimization audit contains a held-out sequence')
        counts[role] += end - start + 1
    if counts != {'heldout_TRAIN_validation': 509, 'optimization_audit': 540}:
        raise ValueError('Evaluation frame counts are not the locked 509 + 540 protocol')
    evaluation_steps = config.get('execution', {}).get('evaluation_steps', [0, 50, 150, 300])
    return {'segments': len(segments), 'frames_per_checkpoint': 1049, 'checkpoints': list(evaluation_steps),
            'counts': counts, 'internal_diagnostic_not_MOTChallenge': True, 'label': 'INTERNAL_DIAGNOSTIC'}


def _measured_sum(accounts, predicate, det_key='detection_positives', track_key='track_positives'):
    det = track = 0
    for account in accounts:
        matched = [branch for branch in account['branches'] if predicate(branch)]
        if not matched:
            return 'UNKNOWN', 'UNKNOWN'
        for branch in matched:
            if branch.get('status') != 'MEASURED':
                return 'UNKNOWN', 'UNKNOWN'
            if branch.get(det_key) == 'NOT_APPLICABLE':
                continue
            det += int(branch[det_key])
            track += int(branch[track_key])
    return det, track


def summarize_assignments(accounts):
    """Sum retained positive indices. Missing indices stay UNKNOWN and are never filled from a denominator."""
    supervised = [account for account in accounts if account.get('status') == 'TRACE_PRESENT']
    if not supervised:
        return {'status': 'UNKNOWN', 'reason': 'no supervised frame retained per-query indices'}
    main_det, main_track = _measured_sum(supervised, lambda branch: branch.get('branch') == 'main')
    dec_det, dec_track = _measured_sum(supervised, lambda branch: branch.get('family') == 'decoder_auxiliary')
    enc_det, enc_track = _measured_sum(supervised, lambda branch: branch.get('family') == 'encoder_auxiliary')
    dn = 0
    dn_known = True
    for account in supervised:
        branches = [branch for branch in account['branches'] if branch.get('family') == 'dn']
        if not branches:
            dn_known = False
            break
        for branch in branches:
            if branch.get('status') != 'MEASURED':
                dn_known = False
                break
            dn += int(branch['dn_positive_count'])
        if not dn_known:
            break
    total = None if main_det == 'UNKNOWN' else main_det + main_track
    return {
        'status': 'MEASURED_WHERE_INDICES_EXIST',
        'supervised_frames': len(supervised),
        'main_detection_positives': main_det,
        'main_track_positives': main_track,
        'main_track_fraction': None if total in (None, 0) or main_track == 'UNKNOWN' else main_track / total,
        'decoder_auxiliary_detection_positives': dec_det,
        'decoder_auxiliary_track_positives': dec_track,
        'encoder_auxiliary_detection_positives': enc_det,
        'encoder_auxiliary_track_positives': enc_track,
        'dn_positive_count': dn if dn_known else 'UNKNOWN',
        'dn_not_counted_as_detection_or_track': True,
    }


def optimization_identity_map(schedule):
    mapping = {}
    for item in schedule['identity_namespace']:
        key = (item[0], item[1], int(item[2]))
        if key[1] in HELDOUT_SEQUENCES or key in mapping:
            raise ValueError('Identity namespace includes a held-out identity or a duplicate')
        mapping[key] = len(mapping)
    if len(mapping) != 235:
        raise ValueError('Identity namespace is not the locked 235 optimization classes')
    return mapping


def _clip_frames(frames):
    if list(frames) != list(range(int(frames[0]), int(frames[0]) + 3)):
        raise ValueError('Clip is not three adjacent frames')
    return [int(v) for v in frames]


def _sequence_records(dataset):
    return {record['entry']['sequence']: record for record in dataset.sequences}


def _partition(record, frame):
    for span in record['entry']['ranges']:
        if span['start'] <= frame <= span['end']:
            return span['partition']
    raise ValueError('Frame is outside declared ranges')


def scan_detector_variants(dataset_root):
    root = Path(dataset_root) / 'MOT17' / 'images'
    if not root.is_dir():
        raise FileNotFoundError('MOT17 image root is missing')
    found = []
    for split in sorted(path for path in root.iterdir() if path.is_dir()):
        for sequence in sorted(path for path in split.iterdir() if path.is_dir()):
            found.append({'split': split.name, 'sequence': sequence.name})
    return found


def validate_data_isolation(config, dataset, schedule, roles, hash_images=False):
    if schedule.get('seed') != config['seed'] or len(schedule['updates']) != 300:
        raise ValueError('Schedule seed or length differs from the locked entry')
    if dataset.manifest_sha256 != config['manifest_sha256']:
        raise ValueError('Loaded manifest hash differs from the lock')
    records = _sequence_records(dataset)
    if set(records) != set(OPTIMIZATION_SEQUENCES + HELDOUT_SEQUENCES):
        raise ValueError('Manifest sequences are not the locked seven FRCNN sequences')
    identities = optimization_identity_map(schedule)
    role_frames = {'optimization': set(), 'heldout_TRAIN_validation': set()}
    role_clips = {'optimization': set(), 'heldout_TRAIN_validation': set()}
    for role in roles['roles']:
        kind = role['role']
        if kind not in role_frames or role['partition'] != 'train':
            raise ValueError('Role file contains an undeclared or non-TRAIN role')
        if kind == 'optimization' and role['sequence'] not in OPTIMIZATION_SEQUENCES:
            raise ValueError('Optimization role contains a held-out sequence')
        if kind == 'heldout_TRAIN_validation' and role['sequence'] not in HELDOUT_SEQUENCES:
            raise ValueError('Held-out role contains an optimization sequence')
        for frames in role['clips']:
            frames = _clip_frames(frames)
            key = (role['sequence'], tuple(frames))
            if key in role_clips[kind]:
                raise ValueError('Duplicate clip inside one role')
            role_clips[kind].add(key)
            for frame in frames:
                if _partition(records[role['sequence']], frame) != 'train':
                    raise ValueError('Role clip leaves the TRAIN partition')
                role_frames[kind].add((role['sequence'], frame))
    if role_frames['optimization'] & role_frames['heldout_TRAIN_validation']:
        raise ValueError('Optimization and held-out frames overlap')
    if len(role_clips['optimization']) != config['optimization_pool_clips'] or len(role_clips['heldout_TRAIN_validation']) != config['heldout_pool_clips']:
        raise ValueError('Role clip totals are not 1591 optimization and 505 held-out')
    scheduled, per_sequence, scheduled_frames = set(), {}, set()
    excluded = {name: set(frames) for name, frames in config['excluded_legacy_frames'].items()}
    for step, update in enumerate(schedule['updates'], 1):
        clips_for_step(schedule, step)
        for item in update:
            frames = _clip_frames(item['frames'])
            key = (item['sequence'], tuple(frames))
            if key in scheduled or key not in role_clips['optimization']:
                raise ValueError('Scheduled clip is duplicated or outside the optimization pool')
            if set(frames) & excluded.get(item['sequence'], set()):
                raise ValueError('Scheduled clip touches the excluded legacy optimization frames')
            record = records[item['sequence']]
            dataset_key = (next(i for i, r in enumerate(dataset.sequences) if r['entry']['sequence'] == item['sequence']), frames[0])
            if dataset_key not in dataset.clips:
                raise ValueError('Scheduled clip is not an adjacent manifest clip')
            scheduled.add(key)
            scheduled_frames.update((item['sequence'], frame) for frame in frames)
            per_sequence[item['sequence']] = per_sequence.get(item['sequence'], 0) + 1
    if len(scheduled) != 1200 or per_sequence != {
            'MOT17-02-FRCNN': 232, 'MOT17-04-FRCNN': 242, 'MOT17-05-FRCNN': 242,
            'MOT17-10-FRCNN': 242, 'MOT17-11-FRCNN': 242}:
        raise ValueError('Scheduled clip totals do not match the locked 1200-clip draw')
    if len(scheduled_frames) != config['scheduled_unique_images']:
        raise ValueError('Scheduled unique image count is not 1541')
    pool_ids, scheduled_ids, heldout_ids = set(), set(), set()
    for sequence, frame in role_frames['optimization']:
        pool_ids |= positive_identity_keys(records[sequence], frame)
    for sequence, frame in scheduled_frames:
        scheduled_ids |= positive_identity_keys(records[sequence], frame)
    for sequence, frame in role_frames['heldout_TRAIN_validation']:
        heldout_ids |= positive_identity_keys(records[sequence], frame)
    if pool_ids != set(identities) or scheduled_ids != set(identities) or heldout_ids & set(identities):
        raise ValueError('Identity namespace does not match optimization GT or leaks held-out identities')
    full_manifest_ids = set(dataset.identity_manifest)
    if not heldout_ids or not heldout_ids <= full_manifest_ids - set(identities):
        raise ValueError('Held-out identities are missing from the manifest or entered the optimization map')
    scenes = {}
    for sequence in list(records):
        dataset_name, scene, detector = scene_parts(sequence)
        if detector != 'FRCNN':
            raise ValueError('Manifest contains a non-FRCNN detector variant')
        scenes.setdefault((dataset_name, scene), set()).add(
            'optimization' if sequence in OPTIMIZATION_SEQUENCES else 'heldout')
    if any(len(roles_for_scene) != 1 for roles_for_scene in scenes.values()):
        raise ValueError('One base video is assigned to both optimization and held-out roles')
    on_disk = scan_detector_variants(config['authorized_read_only_root'])
    manifest_names = set(records)
    siblings = []
    for item in on_disk:
        name = item['sequence']
        if name.count('-') != 2:
            siblings.append({**item, 'disposition': 'UNPARSED'})
            continue
        dataset_name, scene, detector = scene_parts(name)
        base_role = scenes.get((dataset_name, scene))
        in_schedule = any(clip[0] == name for clip in scheduled)
        if name not in manifest_names:
            if in_schedule or (base_role and 'heldout' in base_role and in_schedule):
                raise ValueError('An off-manifest detector variant entered the schedule')
            siblings.append({**item, 'detector': detector, 'base_scene': scene,
                             'disposition': 'EXCLUDED_NOT_IN_MANIFEST'})
        elif in_schedule and name in HELDOUT_SEQUENCES:
            raise ValueError('Held-out sequence entered the schedule')
    image_hashes = {}
    if hash_images:
        for sequence, frame in sorted(scheduled_frames):
            path = records[sequence]['images'][frame]
            image_hashes[str(path)] = file_sha256(path)
        if len(image_hashes) != 1541:
            raise ValueError('Image hash coverage is not the 1541 scheduled frames')
    return {
        'scheduled_clips': 1200,
        'scheduled_unique_images': len(scheduled_frames),
        'optimization_pool_clips': len(role_clips['optimization']),
        'heldout_pool_clips': len(role_clips['heldout_TRAIN_validation']),
        'role_frame_overlap': 0,
        'per_sequence_draws': per_sequence,
        'optimization_identities': len(identities),
        'heldout_identities_excluded': len(heldout_ids),
        'full_manifest_train_identities': len(full_manifest_ids),
        'legacy_frames_excluded': {key: sorted(value) for key, value in excluded.items()},
        'detector_variants_on_disk': len(on_disk),
        'off_manifest_variants': siblings,
        'image_hashes': image_hashes,
        'gt_used_for': 'training_supervision_or_offline_evaluation_only',
        'online_tracker_receives_gt': False,
    }


def data_lock(config, root, identity_map):
    root = Path(root)
    return {
        'stage': 'S0_DIAGNOSTIC',
        'formal_S0_pretraining_complete': False,
        'manifest_sha256': config['manifest_sha256'],
        'schedule_sha256': config['schedule_sha256'],
        'roles_sha256': config['roles_sha256'],
        'initialization_sha256': config['initialization']['sha256'],
        'config_sha256': file_sha256(root / 'configs' / 'm3ar5_s0_diagnostic.yaml'),
        'seed': config['seed'],
        'augmentation_seed': config['augmentation_seed'],
        'identity_namespace': [[key[0], key[1], key[2], index] for key, index in identity_map.items()],
        'maximum_optimizer_steps': 300,
        'diagnostic_deviations': [item['id'] for item in config['diagnostic_deviations']],
    }


def save_expanded_checkpoint(path, root, tracker, reid_criterion, optimizer, scheduler, step, run_id,
                             lock, cursor, consumed_updates, code_commit):
    path = assert_isolated_output(path, root)
    if path.exists():
        raise FileExistsError('Checkpoint exists and cannot be overwritten')
    reject_step_request(step)
    payload = {
        'stage': 'S0_DIAGNOSTIC', 'formal_S0_pretraining_complete': False,
        'reliability_cache_authorized': False, 'initialization': 'official_coco_r50',
        'optimizer_steps': step, 'run_id': run_id, 'sampler_cursor': cursor,
        'consumed_updates': consumed_updates, 'data_config_lock': lock, 'code_commit': code_commit,
        'tracker_state_dict': tracker.state_dict(), 'reid_criterion': reid_criterion.state_dict(),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng': rng_state(),
        'diagnostic_deviations': list(REQUIRED_DEVIATIONS), 'synthetic': False,
        'runtime_gt_sidecar_saved': False,
    }
    with path.open('xb') as stream:
        torch.save(payload, stream)
    digest = file_sha256(path)
    sidecar = Path(str(path) + '.sha256.json')
    with sidecar.open('x') as stream:
        json.dump({'stage': 'S0_DIAGNOSTIC', 'optimizer_steps': step, 'run_id': run_id, 'sha256': digest,
                   'formal_pretraining_complete': False, 'reliability_cache_authorized': False}, stream, indent=2)
    return digest


def load_expanded_checkpoint(path, tracker, reid_criterion, optimizer, scheduler, lock, expected_steps, run_id):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('stage') != 'S0_DIAGNOSTIC' or payload.get('formal_S0_pretraining_complete') or payload.get('reliability_cache_authorized'):
        raise ValueError('Checkpoint is not an incomplete S0 diagnostic artifact')
    if payload.get('initialization') != 'official_coco_r50' or payload.get('run_id') != run_id:
        raise ValueError('Checkpoint does not belong to this fresh COCO-initialized run')
    if payload.get('optimizer_steps') != expected_steps or not 0 <= expected_steps <= 300:
        raise ValueError('Checkpoint step is outside the ledger cursor')
    if payload.get('data_config_lock') != lock:
        raise ValueError('Data lock differs from the checkpoint')
    tracker.load_state_dict(payload['tracker_state_dict'], strict=True)
    reid_criterion.load_state_dict(payload['reid_criterion'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return payload


def validate_resume(ledger, payload, schedule):
    if ledger.pending or ledger.interrupted:
        raise RuntimeError('Pending or interrupted reservation requires manual audit; refusing blind resume')
    if payload['optimizer_steps'] != ledger.committed or payload['run_id'] != ledger.run_id:
        raise ValueError('Checkpoint, ledger and run id are not on the same step')
    consumed = schedule['updates'][:ledger.committed]
    if payload['consumed_updates'] != consumed or payload['sampler_cursor'] != ledger.committed:
        raise ValueError('Sampler cursor does not match the consumed schedule prefix')
    return {'status': 'RESUME_VALIDATED', 'optimizer_steps': ledger.committed, 'optimizer_step_executed_by_validation': False}


def new_run_id(existing):
    stamp = hashlib.sha256(os.urandom(16)).hexdigest()[:8]
    run_id = 'm3ar5-' + stamp
    if run_id in set(existing):
        raise RuntimeError('Run id collision')
    return run_id


class TrainingSingleton:
    """One expanded-training process. The kernel releases the flock if the holder dies.

    Acquiring that released flock is the recovery. It does not replay a reserved
    optimizer step and it does not delete an existing run, ledger, or checkpoint.
    A live holder makes a second start fail before any new run id exists.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.fd = None

    def acquire(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = self.path.read_text(errors='replace')[:500] if self.path.is_file() else ''
            os.close(self.fd)
            self.fd = None
            raise RuntimeError('expanded training already running; second run refused: ' + holder)
        payload = dict(record)
        payload['recovery_replays_reserved_step'] = False
        os.ftruncate(self.fd, 0)
        os.write(self.fd, json.dumps(payload, sort_keys=True).encode())
        return self

    def note(self, record):
        if self.fd is None:
            raise RuntimeError('Training lock is not held')
        payload = dict(record)
        payload['recovery_replays_reserved_step'] = False
        os.lseek(self.fd, 0, os.SEEK_SET)
        os.ftruncate(self.fd, 0)
        os.write(self.fd, json.dumps(payload, sort_keys=True).encode())

    def release(self):
        if self.fd is None:
            return
        os.lseek(self.fd, 0, os.SEEK_SET)
        os.ftruncate(self.fd, 0)
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)
        self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


def open_run_log(path, run_id, resume):
    """Create a new run log exclusively. Resume appends and never truncates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({'event': 'log_resume' if resume else 'log_created', 'run_id': run_id,
                       'pid': os.getpid()}, sort_keys=True) + '\n'
    if resume and path.exists():
        stream = path.open('a')
        stream.write(line)
        stream.flush()
        return stream
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    stream = os.fdopen(fd, 'w')
    stream.write(line)
    stream.flush()
    return stream


def frozen_module_names():
    return ('response', 'reliability', 'interaction', 'writer')


def assert_s0_freeze(tracker):
    configure_s0(tracker)
    frozen = frozen_module_names()
    if any(parameter.requires_grad for name in frozen for parameter in getattr(tracker, name).parameters()):
        raise RuntimeError('S0 freeze did not hold Response, Reliability, Interaction or Writer')
    if not all(parameter.requires_grad for parameter in tracker.reid.parameters()):
        raise RuntimeError('S0 ReID head is not trainable')
    return frozen


def split_emitted_diagnostic(boxes, kinds, target):
    """Offline joint match, then split unmatched FP by decoder source. Not MOTChallenge."""
    from .generalization_audit import metric_match
    if len(kinds) != len(boxes):
        raise ValueError('Every emitted box needs a detection or track source')
    report = metric_match(boxes, target)
    matched = {pair[0] for pair in report['matches']}
    ignored = set(report['ignored_indices'])
    detection_fp = track_fp = 0
    for index, kind in enumerate(kinds):
        if index in matched or index in ignored:
            continue
        if kind == 'detection':
            detection_fp += 1
        elif kind == 'track':
            track_fp += 1
        else:
            raise ValueError('Emitted source must be detection or track')
    if detection_fp + track_fp != report['fp']:
        raise AssertionError('FP split does not cover the joint false positives')
    report['detection_query_fp'] = detection_fp
    report['track_query_fp'] = track_fp
    return report


@torch.no_grad()
def evaluate_internal_segment(model, dataset, sequence, start, end, side, detection_only=False):
    """Natural bootstrap inference. GT is read only after the online step."""
    from .mot_data import ViewMap
    records = _sequence_records(dataset)
    record = records[sequence]
    presence = classify_gt_presence(record, start, end)
    index = next(i for i, item in enumerate(dataset.sequences) if item['entry']['sequence'] == sequence)
    model.eval()
    model.lifecycle.reset()
    birth_frame, birth_gt, last_emission = {}, {}, {}
    previous_track_fp, continued_track_fp = set(), 0
    frames = []
    for number in range(start, end + 1):
        if detection_only:
            model.lifecycle.tracks = []
        frame = dataset.frame(index, number, ViewMap(record['size'], side), read_only=True)
        result = model.infer_frame(frame['image'][None].to(next(model.parameters()).device), frame['view'], bootstrap=True)
        emitted = result.emitted
        boxes = result.original_outputs['pred_boxes'][0]
        k = result.stats['detection']
        if emitted:
            chosen = [result.source_queries[state.track_id] for state in emitted]
            kinds = ['detection' if query < k else 'track' for query in chosen]
            selected = boxes[chosen]
        else:
            kinds, selected = [], boxes.new_zeros((0, 4))
        split = split_emitted_diagnostic(selected, kinds, frame['target'])
        matched = {pair[0] for pair in split['matches']}
        ignored = set(split['ignored_indices'])
        current_track_fp = set()
        if emitted:
            for local, kind in enumerate(kinds):
                if local in matched or local in ignored or kind != 'track':
                    continue
                current_track_fp.add(emitted[local].track_id)
        continued_track_fp += len(current_track_fp & previous_track_fp)
        previous_track_fp = current_track_fp
        events = result.stats['events']
        for event, identity in events:
            if event == 'birth':
                birth_frame[identity] = number
        same = changed = new_hits = frame_duplicate = 0
        for local, gt_index in split['matches']:
            key = frame['target']['train_keys'][gt_index]
            if key is None:
                continue
            identity = emitted[local].track_id
            previous = last_emission.get(key)
            if previous is not None and previous['frame'] == number - 1:
                if previous['id'] == identity:
                    same += 1
                else:
                    changed += 1
            last_emission[key] = {'frame': number, 'id': identity}
            if birth_frame.get(identity) == number:
                if key in birth_gt and birth_gt[key] != identity:
                    frame_duplicate += 1
                birth_gt[key] = identity
            if key in presence[number]['new']:
                new_hits += 1
        frames.append({
            'tp': split['tp'], 'fp': split['fp'], 'fn': split['fn'],
            'detection_query_fp': split['detection_query_fp'], 'track_query_fp': split['track_query_fp'],
            'continuous_accept': sum(event == 'accept' for event, _ in events),
            'retention_failure': sum(event == 'retention_failure' for event, _ in events),
            'duplicate_birth': frame_duplicate,
            'new_target_first_frame_hits': new_hits,
            'new_target_first_frame_total': len(presence[number]['new']),
            'adjacent_same_online_id': same, 'adjacent_changed_online_id': changed,
            'actual_decoder_length': result.stats['actual_decoder_length'],
        })
    summary = score_internal_diagnostic(frames)
    summary['sequence'] = sequence
    summary['range'] = [start, end]
    summary['gt_used_online'] = False
    summary['detection_only'] = bool(detection_only)
    summary['continued_track_fp'] = continued_track_fp
    summary['lifecycle_impl'] = getattr(model, 'lifecycle_impl', 'legacy')
    return summary
