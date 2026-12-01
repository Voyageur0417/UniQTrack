"""R4-R1 saved-record analysis only. Never imported by a training/inference entry."""
from collections import Counter
import random
import torch
from .geometry import iou


def source_partition(record):
    """Partition ONE saved joint assignment, never sum independent matchers."""
    metric = record['emitted']
    sources = record['emitted_source_queries']
    matched = {p: g for p, g in metric['matches']}
    if len(matched) != len(metric['matches']) or len(set(matched.values())) != len(matched):
        raise ValueError('Nonunique joint assignment')
    ignored = set(metric['ignored_indices'])
    if ignored & matched.keys():
        raise ValueError('Positive cannot be ignored')
    result = {'det': Counter(), 'track': Counter()}
    for p, q in enumerate(sources):
        result['det' if q < 500 else 'track'][
            'tp' if p in matched else 'ignore' if p in ignored else 'fp'] += 1
    for name in result:
        for key in ['tp', 'fp', 'ignore']:
            result[name].setdefault(key, 0)
        result[name]['coverage_gap_not_additive_FN'] = metric['valid_gt'] - result[name]['tp']
    assert sum(x['tp'] for x in result.values()) == metric['tp']
    assert sum(x['fp'] for x in result.values()) == metric['fp']
    assert sum(x['ignore'] for x in result.values()) == metric['ignored_predictions']
    return result


def fp_kind(overlap_row, covered_gt):
    """Reuse existing diagnostic IoU>=.5 boundary; no prediction reassignment."""
    adjacent = torch.where(overlap_row >= .5)[0].tolist()
    if any(g in covered_gt for g in adjacent):
        return 'duplicate_compatible'
    if adjacent:
        raise ValueError('Saved assignment is not maximum-cardinality')
    return 'positive_overlap_below_0_5' if bool((overlap_row > 0).any()) else 'zero_person_overlap'


def temporal_class(identity, seen, previous, first_frame):
    if first_frame:
        return 'left_censored_initial'
    if identity in previous:
        return 'continuous_present'
    return 'reappeared' if identity in seen else 'new_valid_identity'


def update_history(history, events):
    for event, identity in events:
        if event == 'birth':
            if identity in history:
                raise ValueError('Repeated online birth ID')
            history[identity] = 0
        elif event in ['accept', 'recover']:
            history[identity] = 0
        elif event in ['inactive', 'retention_failure', 'route_low']:
            history[identity] += 1
        elif event in ['expire', 'invalid_delete', 'invalid_prior_delete']:
            history.pop(identity, None)


def proposed_schedule(roles, seed=42, steps=300):
    """UNAUTHORIZED offline proposal: capped round-robin, without replacement."""
    if not 1 <= steps <= 300:
        raise ValueError('Proposal budget outside 1..300')
    rng = random.Random(seed)
    pools = {}
    for role in roles:
        if role['role'] != 'optimization':
            continue
        if role['partition'] != 'train':
            raise ValueError('Non-TRAIN optimization')
        clips = [list(c) for c in role['clips']]
        if any(c != list(range(c[0], c[0]+3)) or c[0] < role['start'] or c[-1] > role['end'] for c in clips):
            raise ValueError('Clip boundary violation')
        if len({tuple(c) for c in clips}) != len(clips):
            raise ValueError('Duplicate optimization clip')
        rng.shuffle(clips)
        pools[role['sequence']] = clips
    names = sorted(pools)
    rng.shuffle(names)
    cursor = {n: 0 for n in names}
    draws = []
    while len(draws) < steps*4:
        changed = False
        for n in names:
            if cursor[n] < len(pools[n]):
                draws.append({'sequence': n, 'frames': pools[n][cursor[n]]})
                cursor[n] += 1
                changed = True
                if len(draws) == steps*4:
                    break
        if not changed:
            raise ValueError('Insufficient distinct clips')
    return [draws[i:i+4] for i in range(0, len(draws), 4)]
