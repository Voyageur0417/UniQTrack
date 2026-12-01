"""Offline score and persistence summaries.

These functions do not run the tracker and do not choose a production threshold.
"""
import numpy as np


def distribution(values):
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p10': None, 'p50': None, 'p90': None}
    if not np.isfinite(array).all():
        raise FloatingPointError('Nonfinite confidence')
    return {
        'n': int(array.size),
        'mean': float(array.mean()),
        'median': float(np.median(array)),
        'p10': float(np.quantile(array, 0.1)),
        'p50': float(np.quantile(array, 0.5)),
        'p90': float(np.quantile(array, 0.9)),
    }


def overlap(tp_scores, fp_scores):
    tp = np.asarray(list(tp_scores), dtype=np.float64)
    fp = np.asarray(list(fp_scores), dtype=np.float64)
    if tp.size == 0 or fp.size == 0:
        return {'fp_at_or_above_tp_median': None, 'tp_at_or_below_fp_median': None,
                'mean_tp_minus_mean_fp': None}
    tp_median = float(np.median(tp))
    fp_median = float(np.median(fp))
    return {
        'fp_at_or_above_tp_median': float(np.mean(fp >= tp_median)),
        'tp_at_or_below_fp_median': float(np.mean(tp <= fp_median)),
        'mean_tp_minus_mean_fp': float(tp.mean() - fp.mean()),
    }


def auroc(is_tp, scores):
    """Mann-Whitney AUROC. Ignore rows must already be removed."""
    label = np.asarray(is_tp, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    if label.shape != score.shape or label.size == 0:
        raise ValueError('AUROC inputs must be aligned and non-empty')
    positive = int(label.sum())
    negative = int(label.size - positive)
    if positive == 0 or negative == 0:
        return None
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(label.size, dtype=np.float64)
    start = 0
    while start < label.size:
        stop = start + 1
        while stop < label.size and score[order[stop]] == score[order[start]]:
            stop += 1
        # Average 1-based ranks inside a tie.
        average = (start + 1 + stop) / 2
        ranks[order[start:stop]] = average
        start = stop
    return float((ranks[label == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def average_precision(is_tp, scores):
    label = np.asarray(is_tp, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    positive = int(label.sum())
    if positive == 0 or label.size == 0:
        return None
    order = np.argsort(-score, kind='mergesort')
    hits = np.cumsum(label[order])
    precision = hits / np.arange(1, label.size + 1)
    recall = hits / positive
    increment = np.diff(recall, prepend=0)
    return float(np.sum(increment * precision))


def calibration(is_tp, scores, edges=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0000001)):
    label = np.asarray(is_tp, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    rows = []
    total = int(label.size)
    ece = 0.0
    for left, right in zip(edges, edges[1:]):
        chosen = (score >= left) & (score < right)
        count = int(chosen.sum())
        if count == 0:
            rows.append({'bin': [float(left), float(min(right, 1.0))], 'n': 0,
                         'precision': None, 'mean_score': None})
            continue
        precision = float(label[chosen].mean())
        mean_score = float(score[chosen].mean())
        ece += abs(precision - mean_score) * count
        rows.append({'bin': [float(left), float(min(right, 1.0))], 'n': count,
                     'precision': precision, 'mean_score': mean_score})
    return {'bins': rows, 'ece': None if total == 0 else ece / total, 'population': 'emitted_scores_at_or_above_online_gate'}


def fp_at_recall(is_tp, scores, n_gt, targets):
    """Highest-score prefix that first reaches each recall. Not an online rerun."""
    label = np.asarray(is_tp, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    if n_gt <= 0:
        raise ValueError('Recall needs a positive GT count')
    if label.size == 0:
        return {str(target): None for target in targets}
    order = np.argsort(-score, kind='mergesort')
    tp = np.cumsum(label[order])
    fp = np.cumsum(1 - label[order])
    recall = tp / n_gt
    found = {}
    for target in targets:
        hits = np.flatnonzero(recall + 1e-12 >= target)
        if hits.size == 0:
            found[str(target)] = None
            continue
        index = int(hits[0])
        kept_tp = int(tp[index])
        kept_fp = int(fp[index])
        found[str(target)] = {
            'tp': kept_tp, 'fp': kept_fp,
            'precision': kept_tp / (kept_tp + kept_fp),
            'recall': float(recall[index]),
            'threshold': float(score[order[index]]),
        }
    return found


def classify_persistence(frames):
    """Attribute emitted labels without using a future frame to change state.

    frames are one track, already restricted to the frames it emitted.
    """
    ordered = sorted(frames, key=lambda item: item['frame'])
    seen_tp = False
    birth_fp = False
    counts = {
        'tp_frames': 0, 'fp_frames': 0, 'ignore_frames': 0,
        'birth_fp': 0, 'birth_continuation_fp': 0, 'drift_fp': 0, 'other_fp': 0,
        'recover_fp': 0, 'tp_to_fp': 0, 'fp_to_tp': 0,
        'fp_streaks': 0, 'long_fp_streaks': 0, 'fp_frames_in_long_streaks': 0,
        'continued_fp_pairs': 0, 'max_fp_streak': 0,
        'continued_fp_conf_delta_sum': 0.0, 'continued_fp_conf_delta_n': 0,
        'tp_to_fp_conf_delta_sum': 0.0, 'tp_to_fp_conf_delta_n': 0,
    }
    for item in ordered:
        label = item['label']
        if label == 'tp':
            counts['tp_frames'] += 1
            seen_tp = True
        elif label == 'fp':
            counts['fp_frames'] += 1
            if item['event'] == 'birth':
                counts['birth_fp'] += 1
                birth_fp = True
            elif seen_tp:
                counts['drift_fp'] += 1
            elif birth_fp:
                counts['birth_continuation_fp'] += 1
            else:
                counts['other_fp'] += 1
            if item['event'] == 'recover':
                counts['recover_fp'] += 1
        elif label == 'ignore':
            counts['ignore_frames'] += 1
        else:
            raise ValueError('Unknown emitted label')
    for previous, item in zip(ordered, ordered[1:]):
        if item['frame'] != previous['frame'] + 1:
            continue
        if previous['label'] == 'tp' and item['label'] == 'fp':
            counts['tp_to_fp'] += 1
        elif previous['label'] == 'fp' and item['label'] == 'tp':
            counts['fp_to_tp'] += 1
        elif previous['label'] == 'fp' and item['label'] == 'fp':
            counts['continued_fp_pairs'] += 1
            if 'conf' in item and 'conf' in previous:
                counts['continued_fp_conf_delta_sum'] += float(item['conf']) - float(previous['conf'])
                counts['continued_fp_conf_delta_n'] += 1
        if (item['frame'] == previous['frame'] + 1 and previous['label'] == 'tp' and item['label'] == 'fp'
                and 'conf' in item and 'conf' in previous):
            counts['tp_to_fp_conf_delta_sum'] += float(item['conf']) - float(previous['conf'])
            counts['tp_to_fp_conf_delta_n'] += 1
    index = 0
    while index < len(ordered):
        if ordered[index]['label'] != 'fp':
            index += 1
            continue
        end = index
        while (end + 1 < len(ordered) and ordered[end + 1]['label'] == 'fp'
               and ordered[end + 1]['frame'] == ordered[end]['frame'] + 1):
            end += 1
        length = end - index + 1
        counts['fp_streaks'] += 1
        counts['max_fp_streak'] = max(counts['max_fp_streak'], length)
        if length >= 2:
            counts['long_fp_streaks'] += 1
            counts['fp_frames_in_long_streaks'] += length
        index = end + 1
    return counts
