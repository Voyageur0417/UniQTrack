"""Checkpoint IO for the step 301-600 extension. The sealed step-300 writer stays unused."""
import json
from pathlib import Path
import torch

from .bootstrap_optimization import restore_rng, rng_state
from .epoch_rollover import PARENT_RUN, PARENT_SHA, PARENT_STEP
from .expanded_s0 import file_sha256

EXTENSION_STEPS = (400, 500, 600)


def assert_extension_output(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Extension output escapes the project root')
    sealed = root / 'checkpoints' / 'm3ar5'
    sealed_reports = root / 'reports' / 'm3ar5'
    if path == sealed or path.is_relative_to(sealed) or path.is_relative_to(sealed_reports):
        raise ValueError('Refusing to write into the sealed step-300 run')
    if PARENT_RUN in path.parts:
        raise ValueError('Refusing to write into the parent run id')
    return path


def save_extension_checkpoint(path, root, tracker, reid_criterion, optimizer, scheduler, step, run_id,
                              schedule_sha, code_commit):
    path = assert_extension_output(path, root)
    if path.exists():
        raise FileExistsError('Extension checkpoint exists and cannot be overwritten')
    if step not in EXTENSION_STEPS or run_id == PARENT_RUN or run_id.startswith('m3ar5-'):
        raise ValueError('Extension checkpoint step or run id is not the new 400/500/600 run')
    payload = {
        'stage': 'S0_DIAGNOSTIC_EXTENSION',
        'formal_S0_pretraining_complete': False,
        'optimizer_continuation': True,
        'sampling_protocol_extension': True,
        'parent_run_id': PARENT_RUN,
        'parent_checkpoint_sha256': PARENT_SHA,
        'parent_global_step': PARENT_STEP,
        'optimizer_steps': step,
        'run_id': run_id,
        'sampler_extension_cursor': step,
        'extension_schedule_sha256': schedule_sha,
        'code_commit': code_commit,
        'tracker_state_dict': tracker.state_dict(),
        'reid_criterion': reid_criterion.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'rng': rng_state(),
        'lifecycle_impl': 'legacy',
    }
    with path.open('xb') as stream:
        torch.save(payload, stream)
    digest = file_sha256(path)
    sidecar = Path(str(path) + '.sha256.json')
    with sidecar.open('x') as stream:
        json.dump({'stage': 'S0_DIAGNOSTIC_EXTENSION', 'optimizer_steps': step, 'run_id': run_id,
                   'sha256': digest, 'parent_checkpoint_sha256': PARENT_SHA,
                   'extension_schedule_sha256': schedule_sha}, stream, indent=2)
    return digest


def load_extension_checkpoint(path, tracker, reid_criterion, optimizer, scheduler, expected_step, run_id, schedule_sha):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('run_id') != run_id or payload.get('optimizer_steps') != expected_step:
        raise ValueError('Extension checkpoint does not match this run and step')
    if payload.get('parent_checkpoint_sha256') != PARENT_SHA or payload.get('extension_schedule_sha256') != schedule_sha:
        raise ValueError('Extension checkpoint parent or schedule hash changed')
    tracker.load_state_dict(payload['tracker_state_dict'], strict=True)
    reid_criterion.load_state_dict(payload['reid_criterion'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return payload


def assert_adam_continuation(optimizer, scheduler, step, reference_lrs):
    steps = sorted({int(value['step']) for value in optimizer.state.values()})
    if steps != [step]:
        raise RuntimeError('AdamW state step is not the continued global step')
    if int(scheduler.last_epoch) != step:
        raise RuntimeError('Scheduler epoch was reset')
    current = [float(value) for value in scheduler.get_last_lr()]
    if [round(value, 12) for value in current] != [round(float(value), 12) for value in reference_lrs]:
        raise RuntimeError('Learning rate is not continuous')
    return {'adam_steps': steps, 'scheduler_last_epoch': int(scheduler.last_epoch), 'lrs': current}
