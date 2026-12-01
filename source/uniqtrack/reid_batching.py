"""Explicit opt-in TRAIN-only frame2/3 triplet mining; no runtime identity input.

Per-frame CE/ArcFace and frame averaging are unchanged. The only changed sampling
scope is the existing triplet term, evaluated once over frame2/3 valid embeddings.
This is a new reconstruction training convention, not recovered historical code.
"""
import torch
from .identity_policy import valid_raw_identity


class CrossFrameReIDBatch:
    def __init__(self, identities, window_frames=None):
        self.identities = identities
        if len(set(identities.values())) != len(identities): raise ValueError('Identity classes must not alias namespaces')
        if window_frames is not None and (len(window_frames) != 3 or list(window_frames) != list(range(window_frames[0], window_frames[0]+3))):
            raise ValueError('One adjacent three-frame training window required')
        self.window_frames = window_frames
        self.samples = []
        self.scope = None
        self.frame_indices = []
        self.per_frame_triplets = []
        self.excluded_ignore = 0
        self.excluded_unknown = 0

    def add(self, frame, embeddings, target, assignment, terms):
        scope = (frame['dataset'], frame['sequence'], frame['partition'])
        if scope[2] != 'train': raise ValueError('ReID pooling is TRAIN-only')
        if self.scope is not None and scope != self.scope: raise ValueError('ReID pool cannot cross sequence/dataset/partition')
        if self.frame_indices and frame['frame'] != self.frame_indices[-1]+1: raise ValueError('ReID frames must be adjacent')
        if len(self.frame_indices) >= 2: raise ValueError('Only frames2/3 of one clip may be pooled')
        if self.window_frames is not None and frame['frame'] != self.window_frames[len(self.frame_indices)+1]:
            raise ValueError('Only frame2/3 of the declared window may enter ReID pooling')
        source, destination = assignment
        if len(source.unique()) != len(source) or len(destination.unique()) != len(destination):
            raise ValueError('ReID main assignment must be one-to-one')
        ignore = target.get('ignore', torch.zeros(len(target['boxes']), dtype=torch.bool, device=embeddings.device))
        keys = target['train_keys']
        seen_keys = set()
        for q, g in zip(source.tolist(), destination.tolist()):
            if not 0 <= g < len(keys) or not 0 <= q < len(embeddings): raise ValueError('Invalid assignment')
            if bool(ignore[g]):
                self.excluded_ignore += 1
                continue
            key = keys[g]
            if key is None or not valid_raw_identity(key[0],key[-1]) or key not in self.identities:
                self.excluded_unknown += 1
                continue
            if tuple(key[:2]) != scope[:2]: raise ValueError('Identity namespace differs from frame scope')
            if key in seen_keys: raise ValueError('Duplicate positive identity within one frame')
            seen_keys.add(key)
            # Indexing preserves the real upstream graph; no detach or gradient injection.
            self.samples.append((embeddings[q], self.identities[key], frame['frame'], tuple(key)))
        self.scope = scope
        self.frame_indices.append(frame['frame'])
        self.per_frame_triplets.append(terms['triplet'])

    def finalize(self, averaged_original_objective, criterion):
        if len(self.frame_indices) != 2: raise ValueError('Exactly frame2/3 required')
        if self.samples:
            x = torch.stack([s[0] for s in self.samples])
            y = torch.tensor([s[1] for s in self.samples], device=x.device, dtype=torch.long)
            _, terms = criterion(x, y)  # Existing unchanged CE/ArcFace/Triplet implementation.
            same = (y[:, None] == y[None, :]) & ~torch.eye(len(y), device=y.device, dtype=torch.bool)
            other = y[:, None] != y[None, :]
            anchors = same.any(-1) & other.any(-1)
            triplet = terms['triplet']
            positive_pairs, negative_pairs = int(same.sum())//2, int(other.sum())//2
            reason = ('no_same_identity_positive' if not same.any() else 'no_different_identity_negative'
                      if not other.any() else 'all_batch_hard_hinges_satisfied' if float(triplet.detach()) == 0 else 'nonzero_hinge')
        else:
            x = None
            anchors = torch.zeros(0, dtype=torch.bool)
            triplet = averaged_original_objective*0
            positive_pairs = negative_pairs = 0
            reason = 'no_known_nonignored_assigned_identity'
        weight = criterion.weights['triplet']
        old_triplet = sum(v if isinstance(v, torch.Tensor) else averaged_original_objective.new_tensor(v)
                          for v in self.per_frame_triplets)/2
        objective = averaged_original_objective-weight*old_triplet+weight*triplet
        self.triplet, self.embeddings = triplet, x  # Opt-in diagnostics; no detached replacement.
        return objective, {'enabled': True, 'scope': self.scope, 'frames': self.frame_indices,
            'samples': len(self.samples), 'unordered_positive_pairs': positive_pairs,
            'unordered_negative_pairs': negative_pairs, 'valid_triplet_anchors': int(anchors.sum()),
            'excluded_ignore': self.excluded_ignore, 'excluded_unknown': self.excluded_unknown,
            'sample_identity_keys': [s[3] for s in self.samples], 'sample_frames': [s[2] for s in self.samples],
            'pooled_triplet': float(triplet.detach()), 'old_per_frame_triplet_mean': float(old_triplet.detach()),
            'zero_or_nonzero_reason': reason, 'embeddings_require_grad': None if x is None else x.requires_grad,
            'composition': 'unchanged_mean_frame_CE_ArcFace_detector_quality;replace_mean_frame_triplet_with_one_pooled_triplet'}
