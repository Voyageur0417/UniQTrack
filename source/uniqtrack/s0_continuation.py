"""Read-only decision for continuing the sealed 300-step S0 run.

This module does not update parameters and does not rewrite a schedule.
"""
REQUIRED_FIELDS = (
    'tracker_state_dict', 'optimizer', 'scheduler', 'rng', 'sampler_cursor',
    'consumed_updates', 'optimizer_steps', 'data_config_lock',
)
RNG_PARTS = ('python', 'numpy', 'torch', 'cuda')


def inspect_resume(payload, schedule_updates, optimization_clip_count, requested_steps=300):
    """Say whether a later step would be a real resume of this payload.

    A fresh AdamW is not a resume. Extra clips that the sealed schedule never
    emitted are not sampler continuity.
    """
    if requested_steps < 1:
        raise ValueError('Continuation length must be positive')
    missing = [name for name in REQUIRED_FIELDS if payload.get(name) is None]
    rng = payload.get('rng') or {}
    missing.extend('rng.' + part for part in RNG_PARTS if part not in rng)
    state = (payload.get('optimizer') or {}).get('state') or {}
    adam_steps = sorted({int(item['step']) for item in state.values()}) if state else []
    if not state:
        missing.append('optimizer.state')
    step = payload.get('optimizer_steps')
    if (payload.get('scheduler') or {}).get('last_epoch') != step:
        missing.append('scheduler.last_epoch')
    if payload.get('sampler_cursor') != step:
        missing.append('sampler_cursor')
    if adam_steps != [step]:
        missing.append('optimizer.adam_step')
    consumed = payload.get('consumed_updates') or []
    prefix_matches = consumed == list(schedule_updates[:len(consumed)])
    if not prefix_matches:
        missing.append('consumed_updates')
    used = {(item['sequence'], tuple(item['frames'])) for update in consumed for item in update}
    remaining = int(optimization_clip_count) - len(used)
    needed = requested_steps * 4
    scheduled_future = len(schedule_updates) - len(consumed)
    fields_present = not missing
    can_continue = scheduled_future >= requested_steps and remaining >= needed
    return {
        'resume_fields_present': fields_present,
        'missing': missing,
        'optimizer_steps': step,
        'adam_steps': adam_steps,
        'sampler_cursor': payload.get('sampler_cursor'),
        'sampler_prefix_matches': prefix_matches,
        'scheduled_updates': len(schedule_updates),
        'scheduled_future_updates': scheduled_future,
        'remaining_unscheduled_clips': remaining,
        'clips_required': needed,
        'without_replacement_can_supply_request': remaining >= needed,
        'optimizer_step_authorized': bool(fields_present and can_continue),
        'reason': _reason(fields_present, scheduled_future, remaining, needed, requested_steps),
    }


def _reason(fields_present, scheduled_future, remaining, needed, requested_steps):
    if not fields_present:
        return 'resume fields are incomplete'
    if scheduled_future < requested_steps:
        return 'sealed schedule has no further updates; refusing a new sampler or a fresh optimizer'
    if remaining < needed:
        return 'without-replacement pool cannot supply the requested updates'
    return 'continuation matches the sealed schedule'
