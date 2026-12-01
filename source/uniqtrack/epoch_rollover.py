"""Deterministic epoch rollover for steps 301-600.

The sealed 300-step schedule is read only. Epoch 1 is replayed with Random(42)
so its consumed prefix can be checked. The extension then takes the unconsumed
tail and continues into epoch 2. Sampler randomness never uses the torch RNG.
"""
import hashlib
import json
import os
import random
from pathlib import Path

EPOCH1_SEED = 42
EPOCH2_SEED = 4202
EPOCH2_TOKEN = 'uniqtrack-s0-diagnostic-epoch-2-seed-4202'
PARENT_RUN = 'm3ar5-abdc5b36'
PARENT_STEP = 300
PARENT_SHA = '7b750d89c980e096ce79bf67a0cf8183f055bbc878e392da2f7f46da75b8d122'


def replay_epoch(roles, seed):
    """Without-replacement round-robin. Same control flow as the sealed proposal."""
    rng = random.Random(seed)
    pools = {}
    for role in roles:
        if role['role'] != 'optimization':
            continue
        if role['partition'] != 'train':
            raise ValueError('Non-TRAIN optimization role')
        clips = [list(clip) for clip in role['clips']]
        if any(clip != list(range(clip[0], clip[0] + 3)) or clip[0] < role['start'] or clip[-1] > role['end']
               for clip in clips):
            raise ValueError('Clip leaves its TRAIN role')
        rng.shuffle(clips)
        pools[role['sequence']] = clips
    names = sorted(pools)
    rng.shuffle(names)
    cursor = {name: 0 for name in names}
    draws = []
    while True:
        changed = False
        for name in names:
            if cursor[name] < len(pools[name]):
                draws.append({
                    'sequence': name,
                    'frames': list(pools[name][cursor[name]]),
                    'epoch_pool_index': cursor[name],
                })
                cursor[name] += 1
                changed = True
        if not changed:
            return draws


def build_extension(sealed_updates, roles):
    """1200 new draws: the 391-clip tail, then epoch 2. The sealed file is not an input to be edited."""
    if len(sealed_updates) != 300:
        raise ValueError('Sealed schedule is not the 300-step record')
    sealed = [_clip(item, 1) for update in sealed_updates for item in update]
    if len(sealed) != 1200:
        raise ValueError('Sealed schedule does not contain 1200 clips')
    epoch1 = replay_epoch(roles, EPOCH1_SEED)
    if [_identity(item) for item in epoch1[:1200]] != [_identity(item) for item in sealed]:
        raise RuntimeError('Epoch-1 replay does not match the sealed 300-step order')
    tail = [dict(item, epoch=1) for item in epoch1[1200:]]
    if len(tail) != 391:
        raise RuntimeError('Epoch-1 tail is not the expected 391 clips')
    epoch2 = [dict(item, epoch=2) for item in replay_epoch(roles, EPOCH2_SEED)]
    updates, boundary = _assemble(tail, epoch2)
    payload = {
        'protocol': 'S0_EPOCH_ROLLOVER_EXTENSION',
        'not_part_of_sealed_schedule': True,
        'parent_run_id': PARENT_RUN,
        'parent_checkpoint_sha256': PARENT_SHA,
        'parent_global_step': PARENT_STEP,
        'extension_step_range': [301, 600],
        'optimizer_continuation': True,
        'sampling_protocol_extension': True,
        'epoch1_seed': EPOCH1_SEED,
        'epoch1_meaning': 'replay of the sealed Random(42) order; only its unconsumed tail is new',
        'epoch2_seed': EPOCH2_SEED,
        'epoch2_token': EPOCH2_TOKEN,
        'epoch2_meaning': 'independent Random(4202) reshuffle of all 1591 optimization clips',
        'sampler_rng': 'random.Random',
        'uses_torch_rng': False,
        'pool_clips': 1591,
        'previously_consumed_clips': 1200,
        'epoch1_tail_clips': 391,
        'extension_draws': 1200,
        'assembly': 'four_distinct_sequences_tail_first_then_epoch2',
        'assembly_reason': '391 consecutive tail draws are not all groups of four distinct sequences; none are dropped',
        'epoch_boundary': boundary,
        'updates': updates,
    }
    payload['sha256'] = schedule_sha(payload)
    return payload


def schedule_sha(payload):
    body = {key: value for key, value in payload.items() if key != 'sha256'}
    encoded = json.dumps(body, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def _assemble(tail, epoch2):
    """Every tail clip is used. An update always has four sequences, matching the S0 step rule."""
    queue = list(tail)
    fresh = list(epoch2)
    used_tail = []
    updates = []
    crossings = []
    for index in range(300):
        clips, queue, fresh = _take_four(queue, fresh)
        if any(item['sequence'] in ('MOT17-09-FRCNN', 'MOT17-13-FRCNN') for item in clips):
            raise RuntimeError('Held-out sequence entered the extension')
        used_tail.extend(item for item in clips if item['epoch'] == 1)
        update = {'global_step': PARENT_STEP + index + 1, 'extension_step': index + 1, 'clips': clips,
                  'epochs': sorted({item['epoch'] for item in clips})}
        updates.append(update)
        if update['epochs'] == [1, 2]:
            crossings.append({
                'global_step': update['global_step'],
                'old_epoch_clips': [item for item in clips if item['epoch'] == 1],
                'new_epoch_clips': [item for item in clips if item['epoch'] == 2],
            })
    if sorted(_identity(item) for item in used_tail) != sorted(_identity(item) for item in tail):
        raise RuntimeError('Epoch-1 tail clips were dropped or duplicated')
    if not crossings:
        raise RuntimeError('No update crosses the epoch boundary')
    return updates, {
        'crossing_updates': crossings,
        'tail_clips_consumed': len(used_tail),
        'tail_clips_dropped': 0,
        'first_crossing_global_step': crossings[0]['global_step'],
        'last_crossing_global_step': crossings[-1]['global_step'],
    }


def _take_four(queue, fresh):
    chosen, deferred = [], []
    while queue and len(chosen) < 4:
        clip = queue.pop(0)
        if clip['sequence'] not in {item['sequence'] for item in chosen}:
            chosen.append(clip)
        else:
            deferred.append(clip)
    queue = deferred + queue
    held = []
    scanned = 0
    limit = len(fresh) + 1
    while len(chosen) < 4:
        if not fresh or scanned >= limit:
            raise RuntimeError('Epoch 2 cannot fill four distinct sequences')
        clip = fresh.pop(0)
        scanned += 1
        if clip['sequence'] not in {item['sequence'] for item in chosen}:
            chosen.append(clip)
        else:
            held.append(clip)
    fresh = held + fresh
    return chosen, queue, fresh


def _clip(item, epoch):
    return {'sequence': item['sequence'], 'frames': list(item['frames']), 'epoch': epoch,
            'epoch_pool_index': item.get('epoch_pool_index')}


def _identity(item):
    return item['sequence'], tuple(item['frames'])


class ExtensionLedger:
    """Journal for global steps 301-600. It never opens the sealed 300-step ledger."""

    def __init__(self, path, run_id, start=301, final=600):
        if start != 301 or final != 600 or not run_id:
            raise ValueError('Extension ledger covers global steps 301 through 600')
        self.path = Path(path)
        self.run_id = run_id
        self.start = start
        self.final = final
        self.rows = []
        if self.path.exists():
            self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        self._validate()

    def _validate(self):
        reserved, committed, interrupted = [], [], []
        for row in self.rows:
            if row.get('run_id') != self.run_id:
                raise RuntimeError('Extension ledger run id changed')
            if row['event'] == 'reserved':
                reserved.append(row['step'])
            elif row['event'] == 'committed':
                committed.append(row['step'])
            elif row['event'] == 'interrupted':
                interrupted.append(row)
            else:
                raise RuntimeError('Unknown extension ledger event')
        expected = list(range(self.start, self.start + len(reserved)))
        if reserved != expected or committed != expected[:len(committed)]:
            raise RuntimeError('Extension ledger steps are not the 301-600 prefix')
        if not (len(committed) == len(reserved) or len(reserved) == len(committed) + 1):
            raise RuntimeError('Extension reservation and commit counts diverged')
        if reserved and reserved[-1] > self.final:
            raise RuntimeError('Extension ledger passed step 600')
        if interrupted and (len(interrupted) != 1 or len(reserved) != len(committed) + 1
                           or interrupted[0]['step'] != reserved[-1]):
            raise RuntimeError('Interrupted marker does not match the pending extension step')
        self.reserved = reserved
        self.committed = committed
        self.interrupted = bool(interrupted)

    @property
    def pending(self):
        return len(self.reserved) != len(self.committed)

    def append(self, event, step, reason=None):
        row = {'event': event, 'step': step, 'run_id': self.run_id, 'parent_global_step': PARENT_STEP}
        if reason is not None:
            row['reason'] = reason
        with self.path.open('a') as stream:
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.rows.append(row)
        self._validate()

    def reserve(self):
        if self.pending or (self.reserved and self.reserved[-1] >= self.final):
            raise RuntimeError('Extension budget exhausted or a reservation is already pending')
        self.append('reserved', self.start + len(self.reserved))

    def commit(self):
        if len(self.reserved) != len(self.committed) + 1:
            raise RuntimeError('No pending extension optimizer step')
        self.append('committed', self.reserved[-1])

    def interrupt(self, reason):
        if not self.pending or self.interrupted:
            raise RuntimeError('Only one pending extension reservation can be marked interrupted')
        self.append('interrupted', self.reserved[-1], reason=reason)
