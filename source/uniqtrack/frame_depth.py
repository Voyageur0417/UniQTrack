"""Pre-registered frame-level depth rules. Thresholds stay fixed after the run.

Harm counts a false positive, a miss, an internal identity change, and a
continued false track. The continued false track is intentional extra weight.
A one-event gap is D4_SUFFICIENT. GT labels are offline only.
"""
from statistics import median

MARGIN = 2
WITHIN_VIDEO_FLOOR = 0.10
FRAME_LEVEL_SEQUENCES = 3
ORACLE_HARM_RATIO = 0.85
ORACLE_D6_FRACTION_MAX = 0.50
RULE_CAPTURE = 0.50
PREDICT_AUC = 0.65
FEATURE_AUC = 0.60
REID_COSINE_MIN = 0.80
SWITCH_ID_RATE_MAX = 0.15
REF_L1_MAX = 0.05
RULE_INACTIVE_MIN = 5
RULE_CONF_BELOW = 0.6
RANDOM_DRAWS = 20
RANDOM_SEED = 42
FIT_SEQUENCES = ('MOT17-04-FRCNN', 'MOT17-05-FRCNN')
DEVELOPMENT_SEQUENCES = ('MOT17-02-FRCNN',)
REPORT_SEQUENCES = ('MOT17-10-FRCNN', 'MOT17-11-FRCNN')
FEATURE_NAMES = (
    'n_tracks', 'n_active', 'n_inactive', 'age_mean', 'age_max', 'age_std',
    'conf_mean', 'conf_min', 'conf_std', 'kalman_trace_mean', 'shift_l1_mean',
    'camera_dx_median', 'camera_dx_std', 'prev_recover', 'prev_identity_change',
    'prev_continued_fp', 'enc_score_max', 'enc_score_mean', 'enc_score_std', 'enc_topk_mean',
)
D6_NECESSARY = 'D6_NECESSARY'
D4_BETTER = 'D4_BETTER'
D4_SUFFICIENT = 'D4_SUFFICIENT'
PROMISING = 'DYNAMIC_DEPTH_RESEARCH_PROMISING'
NOT_ESTABLISHED = 'FRAME_LEVEL_ADAPTIVITY_NOT_ESTABLISHED'
NOT_PREDICTABLE = 'DEPTH_DEMAND_NOT_PREDICTABLE_YET'
NEEDS_ALIGNMENT = 'DEPTH_SWITCHING_REQUIRES_ALIGNMENT'
NO_ORACLE_ROOM = 'FRAME_LEVEL_DIFFERENCE_WITHOUT_ORACLE_ROOM'


def harm(metrics):
    return int(metrics['fn'] + metrics['fp'] + metrics['identity_change'] + metrics['continued_track_fp'])


def label_demand(harm_d6, harm_d4):
    gap = int(harm_d4) - int(harm_d6)
    if gap >= MARGIN:
        return D6_NECESSARY
    if -gap >= MARGIN:
        return D4_BETTER
    return D4_SUFFICIENT


def sequence_variation(labels):
    total = len(labels)
    if total == 0:
        raise ValueError('A sequence needs at least one labeled frame')
    necessary = sum(item == D6_NECESSARY for item in labels) / total
    other = 1.0 - necessary
    return {
        'frames': total,
        'd6_necessary_rate': necessary,
        'd4_better_rate': sum(item == D4_BETTER for item in labels) / total,
        'd4_sufficient_rate': sum(item == D4_SUFFICIENT for item in labels) / total,
        'both_sides': necessary >= WITHIN_VIDEO_FLOOR and other >= WITHIN_VIDEO_FLOOR,
    }


def frame_level_established(per_sequence):
    both = sum(item['both_sides'] for item in per_sequence)
    return {'sequences_with_both_sides': both, 'established': both >= FRAME_LEVEL_SEQUENCES}


def oracle_action(harm_d6, harm_d4):
    """Tie goes to the cheaper depth. This choice uses offline harm, not a router."""
    if int(harm_d4) < int(harm_d6):
        return 'D4'
    if int(harm_d6) < int(harm_d4):
        return 'D6'
    return 'D4'


def simple_history_action(features):
    """One frozen rule. Constants are not refit on MOT17-10 or MOT17-11."""
    choose_d6 = (
        features['prev_identity_change'] > 0
        or features['prev_recover'] > 0
        or features['n_inactive'] >= RULE_INACTIVE_MIN
        or features['conf_mean'] < RULE_CONF_BELOW
    )
    return 'D6' if choose_d6 else 'D4'


def policy_summary(rows, actions):
    if len(rows) != len(actions):
        raise ValueError('Policy actions must align with frames')
    harm_sum = tp = fp = fn = identity = d6 = 0
    for row, action in zip(rows, actions):
        if action not in ('D4', 'D6'):
            raise ValueError('Depth action must be D4 or D6')
        chosen = row['d6'] if action == 'D6' else row['d4']
        harm_sum += harm(chosen)
        tp += chosen['tp']
        fp += chosen['fp']
        fn += chosen['fn']
        identity += chosen['identity_change']
        d6 += action == 'D6'
    count = len(rows)
    fraction = d6 / count
    return {
        'frames': count,
        'mean_harm': harm_sum / count,
        'tp': tp, 'fp': fp, 'fn': fn,
        'identity_change': identity,
        'd6_fraction': fraction,
        'mean_depth': 4.0 + 2.0 * fraction,
    }


def _rates_by_sequence(rows, actions):
    grouped = {}
    for row, action in zip(rows, actions):
        grouped.setdefault(row['sequence'], []).append(action == 'D6')
    return {name: sum(values) / len(values) for name, values in grouped.items()}


def random_policy_mean(rows, oracle_actions, seed=RANDOM_SEED, draws=RANDOM_DRAWS):
    import numpy as np
    rates = _rates_by_sequence(rows, oracle_actions)
    generator = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        actions = []
        for row in rows:
            actions.append('D6' if generator.random() < rates[row['sequence']] else 'D4')
        means.append(policy_summary(rows, actions)['mean_harm'])
    return float(sum(means) / len(means))


def oracle_space(fixed_d6, fixed_d4, oracle, random_mean):
    better = min(fixed_d6['mean_harm'], fixed_d4['mean_harm'])
    reduction = better - oracle['mean_harm']
    return {
        'better_fixed_mean_harm': better,
        'oracle_reduction': reduction,
        'within_depth_budget': oracle['d6_fraction'] <= ORACLE_D6_FRACTION_MAX,
        'beats_better_fixed': oracle['mean_harm'] <= better * ORACLE_HARM_RATIO,
        'beats_random': oracle['mean_harm'] < random_mean,
        'space': (
            oracle['mean_harm'] <= better * ORACLE_HARM_RATIO
            and oracle['d6_fraction'] <= ORACLE_D6_FRACTION_MAX
            and oracle['mean_harm'] < random_mean
        ),
    }


def rule_captures_oracle(fixed_d6, fixed_d4, oracle, rule):
    better = min(fixed_d6['mean_harm'], fixed_d4['mean_harm'])
    oracle_reduction = better - oracle['mean_harm']
    rule_reduction = better - rule['mean_harm']
    captured = oracle_reduction > 0 and rule_reduction >= RULE_CAPTURE * oracle_reduction
    return {
        'oracle_reduction': oracle_reduction,
        'rule_reduction': rule_reduction,
        'captured': captured,
        'within_depth_budget': rule['d6_fraction'] <= ORACLE_D6_FRACTION_MAX,
    }


def temporal_split(rows):
    """First half of each fit sequence trains. The later half validates."""
    train, valid = [], []
    for name in FIT_SEQUENCES:
        ordered = sorted((row for row in rows if row['sequence'] == name), key=lambda item: item['frame'])
        cut = len(ordered) // 2
        if cut == 0 or cut == len(ordered):
            raise ValueError(f'{name} cannot be split in half')
        train.extend(ordered[:cut])
        valid.extend(ordered[cut:])
    return train, valid


def _matrix(rows):
    import numpy as np
    values = [[float(row['features'][name]) for name in FEATURE_NAMES] for row in rows]
    target = [row['label'] == D6_NECESSARY for row in rows]
    return np.asarray(values, dtype=float), np.asarray(target, dtype=int)


def _auc(target, score):
    from sklearn.metrics import roc_auc_score
    if len(set(target.tolist())) < 2:
        return None
    return float(roc_auc_score(target, score))


def fit_predictability(rows):
    """Logistic model on the frozen feature list. No search and no 10/11 refit."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    train, valid = temporal_split(rows)
    x_train, y_train = _matrix(train)
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(C=1.0, max_iter=400, class_weight='balanced')
    model.fit((x_train - center) / scale, y_train)
    related = []
    for index, name in enumerate(FEATURE_NAMES):
        auc = _auc(y_train, x_train[:, index])
        if auc is not None and max(auc, 1.0 - auc) >= FEATURE_AUC:
            related.append({'feature': name, 'train_auc': auc, 'direction': 'high' if auc >= 0.5 else 'low'})
    def evaluate(split):
        if not split:
            return None
        matrix, target = _matrix(split)
        score = model.predict_proba((matrix - center) / scale)[:, 1]
        return {'auc': _auc(target, score), 'positive_rate': float(target.mean()), 'frames': len(split)}
    validation = evaluate(valid)
    return {
        'related_features': related,
        'validation': validation,
        'predictable': validation['auc'] is not None and validation['auc'] >= PREDICT_AUC,
        'model': model,
        'center': center,
        'scale': scale,
    }


def evaluate_frozen(bundle, rows):
    matrix, target = _matrix(rows)
    score = bundle['model'].predict_proba((matrix - bundle['center']) / bundle['scale'])[:, 1]
    return {'auc': _auc(target, score), 'positive_rate': float(target.mean()), 'frames': len(rows)}


def compatibility_failures(rows):
    cosines = [row['reid_cosine_layer4'] for row in rows if row.get('reid_cosine_layer4') is not None]
    references = [row['ref_l1'] for row in rows if row.get('ref_l1') is not None]
    switches = [row['switch_id_rate_d4_into_d6'] for row in rows if row.get('switch_id_rate_d4_into_d6') is not None]
    into_d4 = [row['switch_id_rate_d6_into_d4'] for row in rows if row.get('switch_id_rate_d6_into_d4') is not None]
    summary = {
        'reid_cosine_layer4_median': None if not cosines else float(median(cosines)),
        'ref_l1_median': None if not references else float(median(references)),
        'd4_into_d6_mean': None if not switches else float(sum(switches) / len(switches)),
        'd6_into_d4_mean': None if not into_d4 else float(sum(into_d4) / len(into_d4)),
    }
    failures = []
    if summary['reid_cosine_layer4_median'] is not None and summary['reid_cosine_layer4_median'] < REID_COSINE_MIN:
        failures.append('reid_space')
    if summary['ref_l1_median'] is not None and summary['ref_l1_median'] > REF_L1_MAX:
        failures.append('reference_box')
    if summary['d4_into_d6_mean'] is not None and summary['d4_into_d6_mean'] > SWITCH_ID_RATE_MAX:
        failures.append('d4_history_into_d6')
    if summary['d6_into_d4_mean'] is not None and summary['d6_into_d4_mean'] > SWITCH_ID_RATE_MAX:
        failures.append('d6_history_into_d4')
    summary['failures'] = failures
    summary['requires_alignment'] = bool(failures)
    return summary


def research_decision(frame_level, predictable, oracle_has_space, requires_alignment):
    flags = []
    if not frame_level:
        flags.append(NOT_ESTABLISHED)
    elif not predictable:
        flags.append(NOT_PREDICTABLE)
    elif not oracle_has_space:
        flags.append(NO_ORACLE_ROOM)
    else:
        flags.append(PROMISING)
    if requires_alignment:
        flags.append(NEEDS_ALIGNMENT)
    return {
        'flags': flags,
        'router_authorized': False,
        'joint_training_before_router': PROMISING in flags or NEEDS_ALIGNMENT in flags,
        'paper_claim_supported': False,
    }
