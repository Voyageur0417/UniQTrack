"""Read-only, root-bounded MOT inventory and explicit controlled-split manifests.

No traversal of result folders, converted labels or other projects. Header checking
is exhaustive when requested; it is not a claim of full JPEG pixel decoding.
"""
import configparser
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from PIL import Image
from .mot_data import sha256, AdjacentMOTDataset
from .identity_policy import valid_raw_identity

MOT17_SPLITS = {
    '02': (240, 300, 600), '04': (420, 525, 1050), '05': (334, 418, 837),
    '09': (209, 262, 525), '10': (261, 327, 654), '11': (360, 450, 900),
    '13': (300, 375, 750),
}


def bounded(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes authorized root: {path}')
    return path


def inspect_sequence(path, root, check_headers=True, dataset=None):
    path = bounded(path, root)
    if dataset is None:dataset='DanceTrack' if path.name.startswith('dancetrack') else 'MOT'
    result = {'path': str(path), 'sequence': path.name, 'errors': []}
    ini = bounded(path/'seqinfo.ini', root)
    if not ini.is_file():
        result['errors'].append('missing seqinfo.ini')
        return result
    config = configparser.ConfigParser()
    config.read(ini)
    info = config['Sequence']
    length, width, height = [int(info[k]) for k in ['seqLength', 'imWidth', 'imHeight']]
    folder = bounded(path/info.get('imDir', 'img1'), root)
    images = {}
    if folder.is_dir():
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() == info.get('imExt', '.jpg').lower() and f.stem.isdigit():
                bounded(f, root)
                frame = int(f.stem)
                if frame in images: result['errors'].append(f'duplicate image index {frame}')
                images[frame] = f
    missing = sorted(set(range(1, length+1))-images.keys())
    extra = sorted(images.keys()-set(range(1, length+1)))
    if missing or extra: result['errors'].append('image indices differ from seqLength')
    bad_headers = []
    if check_headers:
        for frame, f in images.items():
            try:
                with Image.open(f) as image:
                    if image.size != (width, height): bad_headers.append([frame, 'size mismatch', list(image.size)])
            except (OSError, ValueError) as exc: bad_headers.append([frame, str(exc)])
        if bad_headers: result['errors'].append('invalid image headers or dimensions')
    result.update(length=length, width=width, height=height, image_count=len(images),
                  missing_frames=missing, extra_frames=extra, bad_headers=bad_headers,
                  checked_headers=check_headers, seqinfo_sha256=sha256(ini))
    gt = bounded(path/'gt/gt.txt', root)
    result['gt_present'] = gt.is_file()
    if not gt.is_file(): return result  # Normal for an official test sequence.
    counts, identities, positive_ids, by_frame = {}, set(), set(), {}
    rows = ignored = positive = unknown = visibility_missing = oob = 0
    invalid_rows, duplicate_positives = [], []
    seen = set()
    for number, line in enumerate(gt.read_text().splitlines(), 1):
        if not line.strip(): continue
        rows += 1
        try:
            v = [float(x) for x in line.split(',')]
            if len(v) < 9 or not all(math.isfinite(x) for x in v): raise ValueError('nonfinite or short row')
            f, identity = v[:2]
            if f != int(f) or identity != int(identity) or not 1 <= f <= length: raise ValueError('frame/ID')
            if int(f) not in images: raise ValueError('GT frame has no image')
            if v[4] <= 0 or v[5] <= 0: raise ValueError('width/height')
            if v[8] != -1 and not 0 <= v[8] <= 1: raise ValueError('visibility')
            identities.add(int(identity))
            counts[str(int(v[7]))] = counts.get(str(int(v[7])), 0)+1
            ignore = v[6] == 0 or v[7] != 1
            ignored += ignore
            positive += not ignore
            unknown += not valid_raw_identity(dataset,identity)
            visibility_missing += v[8] == -1
            x, y, w, h = v[2]-1, v[3]-1, v[4], v[5]
            oob += x < 0 or y < 0 or x+w > width or y+h > height
            by_frame.setdefault(int(f), [0, 0])[int(ignore)] += 1
            if not ignore and valid_raw_identity(dataset,identity):
                positive_ids.add(int(identity))
                key = (int(f), int(identity))
                if key in seen: duplicate_positives.append([number, *key])
                seen.add(key)
        except ValueError as exc: invalid_rows.append([number, str(exc)])
    if invalid_rows: result['errors'].append('invalid GT rows')
    if duplicate_positives: result['errors'].append('duplicate positive identities per frame')
    # Frame counts permit selecting genuinely ignore-free clips without dropping annotations.
    result.update(gt_rows=rows, positive_rows=positive, ignore_rows=ignored,
                  identity_count=len(identities), positive_identity_count=len(positive_ids),
                  unknown_identity_rows=unknown, visibility_missing_rows=visibility_missing,
                  visibility_present_rows=rows-visibility_missing, class_counts=counts,
                  out_of_image_boxes=oob, invalid_gt_rows=invalid_rows,
                  duplicate_positive_rows=duplicate_positives, frame_counts=by_frame,
                  gt_sha256=sha256(gt))
    return result


def discover(root, check_headers=True, workers=8):
    root = Path(root).resolve()
    jobs = []
    split_dirs = {}
    for dataset in ['MOT17', 'MOT20', 'DanceTrack']:
        base = root/dataset
        if dataset != 'DanceTrack': base = base/'images'
        for split in (['train', 'test'] if dataset != 'DanceTrack' else ['train', 'val', 'test']):
            folder = bounded(base/split, root)
            split_dirs[f'{dataset}/{split}'] = {'path': str(folder), 'exists': folder.is_dir()}
            if not folder.is_dir(): continue
            for sequence in sorted(folder.iterdir()):
                resolved = bounded(sequence, root)  # Symlink targets must remain in authorized root.
                if not resolved.is_dir() or not sequence.name.startswith(('MOT17-', 'MOT20-', 'dancetrack')): continue
                jobs.append((dataset, split, sequence.name, resolved))
    def run(job):
        dataset, split, name, path = job
        record = inspect_sequence(path, root, check_headers,dataset=dataset)
        return dict(record, dataset=dataset, split=split, sequence=name)
    with ThreadPoolExecutor(max_workers=workers) as pool: records = list(pool.map(run, jobs))
    return {'authorized_read_only_root': str(root), 'split_directories': split_dirs,
            'scope': 'only named dataset train/val/test; all image headers, not full JPEG decode',
            'sequences': records}


def mot17_manifest(inventory):
    sequences = []
    for number, (train_end, calibration_end, length) in MOT17_SPLITS.items():
        name = f'MOT17-{number}-FRCNN'
        candidates = [r for r in inventory['sequences'] if r['dataset'] == 'MOT17' and r['split'] == 'train' and r['sequence'] == name]
        if len(candidates) != 1: raise ValueError(f'Missing/nonunique FRCNN sequence: {name}')
        record = candidates[0]
        if record['errors'] or not record['gt_present'] or record['length'] != length:
            raise ValueError(f'Invalid FRCNN source: {name}: {record["errors"]}')
        sequences.append({'dataset': 'MOT17', 'sequence': name, 'path': record['path'], 'ranges': [
            {'partition': 'train', 'start': 1, 'end': train_end},
            {'partition': 'calibration', 'start': train_end+1, 'end': calibration_end},
            {'partition': 'reporting', 'start': calibration_end+1, 'end': length}]})
    return {'schema': 'uniqtrack_mot_v1', 'synthetic': False,
            'protocol': 'reconstruction_spec_v1.0_section_8.1_exact_MOT17_FRCNN', 'sequences': sequences}


def validate_manifest(manifest, root, check_headers=True):
    payload = json.loads(Path(manifest).read_text())
    if payload.get('protocol') == 'reconstruction_spec_v1.0_section_8.1_exact_MOT17_FRCNN':
        expected = {f'MOT17-{number}-FRCNN': [
            {'partition': 'train', 'start': 1, 'end': a},
            {'partition': 'calibration', 'start': a+1, 'end': b},
            {'partition': 'reporting', 'start': b+1, 'end': length}]
            for number, (a, b, length) in MOT17_SPLITS.items()}
        declared = {s['sequence']: s['ranges'] for s in payload['sequences'] if s['dataset'] == 'MOT17'}
        if declared != expected or len(payload['sequences']) != 7:
            raise ValueError('Declared exact paper protocol differs from the seven locked FRCNN partitions')
    paths = []
    for sequence in payload['sequences']:
        path = Path(sequence['path'])
        if not path.is_absolute(): path = Path(manifest).parent/path
        path = bounded(path, root)
        if path in paths: raise ValueError('Sequence aliases would duplicate data across partitions')
        paths.append(path)
        record = inspect_sequence(path, root, check_headers)
        if record['errors'] or not record['gt_present']: raise ValueError(f'Invalid manifest source: {record}')
    datasets = {p: AdjacentMOTDataset(manifest, partition=p) for p in ['train', 'calibration', 'reporting']}
    return {'manifest_sha256': sha256(manifest), 'valid': True,
            'clips': {p: len(d) for p, d in datasets.items()},
            'train_identity_count': len(datasets['train'].identity_manifest),
            'identity_scope': '(dataset,sequence,raw_id); classes built from TRAIN only'}


def ignore_free_candidates(manifest, inventory):
    records = {r['path']: r for r in inventory['sequences'] if r.get('gt_present')}
    result = []
    for entry in manifest['sequences']:
        record = records[entry['path']]
        spans = [r for r in entry['ranges'] if r['partition'] == 'train']
        for span in spans:
            starts = [f for f in range(span['start'], span['end']-1)
                      if all(record['frame_counts'].get(i, [0, 0])[1] == 0 for i in range(f, f+3))]
            result.append({'sequence': entry['sequence'], 'count': len(starts), 'first_starts': starts[:20]})
    return result
