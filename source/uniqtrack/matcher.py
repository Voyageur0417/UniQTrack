from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class TrackIdentity:
    query_index: int  # full output query index, detection queries first
    online_id: int
    birth_frame: int
    train_key: tuple | None  # dataset, sequence, raw id; TRAIN-ONLY


class IdentityMatcher(torch.nn.Module):
    """B track-priority matching; official Hungarian on remaining valid GT only.

    Unknown identity GT may supervise detection/box but never ReID.
    Ignored GT are excluded; ignored predictions can be supplied independently.
    """
    def __init__(self, upstream_matcher, n_detection, tracks):
        super().__init__()
        self.upstream_matcher = upstream_matcher
        self.n_detection = n_detection
        self.tracks = tracks

    @torch.no_grad()
    def forward(self, outputs, targets):
        result = []
        for batch, gt in enumerate(targets):
            count = len(gt['boxes'])
            ignore = gt.get('ignore', torch.zeros(count, dtype=torch.bool, device=gt['boxes'].device))
            keys = gt.get('train_keys', [None]*count)
            available = [j for j in range(count) if not bool(ignore[j])]
            pairs, occupied = [], set()
            tracks = self.tracks[batch]
            for t in sorted(tracks, key=lambda t: (t.birth_frame, t.online_id)):
                if t.query_index >= outputs['pred_logits'].shape[1]:
                    continue  # Encoder aux has discovery queries only, no propagated tracks.
                if t.train_key is None:
                    continue
                matching = [j for j in available if keys[j] == t.train_key and j not in occupied]
                if matching:
                    j = matching[0]
                    pairs.append((t.query_index, j))
                    occupied.add(j)
            remaining = sorted((j for j in available if j not in occupied),
                               key=lambda j: (keys[j] is None, str(keys[j]), j))
            if remaining and self.n_detection:
                detection = {k: outputs[k][batch:batch+1, :self.n_detection]
                             for k in ('pred_logits', 'pred_boxes')}
                subset = {'boxes': gt['boxes'][remaining], 'labels': gt['labels'][remaining]}
                source, destination = self.upstream_matcher(detection, [subset])[0]
                pairs.extend((int(i), remaining[int(j)]) for i, j in zip(source, destination))
            pairs.sort()
            device = outputs['pred_logits'].device
            src = torch.tensor([i for i, _ in pairs], device=device, dtype=torch.long)
            dst = torch.tensor([j for _, j in pairs], device=device, dtype=torch.long)
            if len(dst.unique()) != len(dst):
                raise AssertionError('Duplicate GT positive across Track/Detection union')
            result.append((src, dst))
        return result


def identity_targets(gt, matched_gt_indices, global_manifest):
    """Manifest must be created from TRAIN partitions only; unknown IDs mask to -1."""
    keys = gt.get('train_keys', [None]*len(gt['boxes']))
    return torch.tensor([global_manifest.get(keys[int(i)], -1) for i in matched_gt_indices],
                        dtype=torch.long, device=matched_gt_indices.device)
