"""Eight-frame Writer trainer. The sealed three-frame S0 trainer is not modified.

Frames 1–5 run without gradient and are detached. Frames 6–8 keep the graph.
The writer runs after the decoder, so a frame's own detection loss does not
reach that frame's write. Losses on frames 7 and 8 are the future-frame signal
for writes at frames 6 and 7. The frame-8 write is truncated and has no future
loss inside the window. This is the declared truncated BPTT.
"""
import torch
from .mot_training import ThreeImageTrainer, device_target
from .upstream import reconstruction_config

WINDOW = 8
GRAD_FROM = 6


def window_plan():
    return {
        'window': WINDOW,
        'no_grad_frames': list(range(1, GRAD_FROM)),
        'grad_frames': list(range(GRAD_FROM, WINDOW + 1)),
        'loss_frames': list(range(GRAD_FROM, WINDOW + 1)),
        'future_writer_signal': 'frames 7 and 8 losses reach writes from frames 6 and 7',
        'truncated_write': 'frame 8 write has no frame 9',
        'reid_pool': 'per-frame ReID only; the sealed three-frame pool is not modified',
    }


def validate_window(frames):
    if len(frames) != WINDOW:
        raise ValueError('Writer window requires 8 frames')
    numbers = [frame['frame'] for frame in frames]
    if numbers != list(range(numbers[0], numbers[0] + WINDOW)):
        raise ValueError('Writer window frames are not consecutive')
    if len({(frame['dataset'], frame['sequence'], frame['partition']) for frame in frames}) != 1:
        raise ValueError('Writer window must stay in one sequence')
    if frames[0]['partition'] != 'train':
        raise ValueError('Writer window must come from the train partition')
    if any(frame['view'].flip or frame['view'].brightness != 1. for frame in frames):
        raise ValueError('Writer window uses the original view on every frame')


class WriterWindowTrainer:
    def __init__(self, model, identities):
        self.helper = ThreeImageTrainer(
            model, identities, epoch=1, bootstrap=True, reid_batching=False,
            ignore_mask=True, diagnostics=False)
        # Quality loss stays on. K=500 is selected by forward_frame(bootstrap=True), not by this flag.
        self.helper.bootstrap = False

    def __call__(self, frames):
        validate_window(frames)
        from .mot_data import assert_training_frame
        for frame in frames:assert_training_frame(frame)
        helper = self.helper
        model = helper.tracker
        device = next(model.parameters()).device
        raw_targets = [device_target(frame['target'], device) for frame in frames]
        from .ignore_reference import prepare_ignore_targets
        targets = prepare_ignore_targets(raw_targets).valid
        model.train()
        model.lifecycle.reset()
        model.writer.reset_write_stats()
        helper.sidecar = {}
        losses = []
        records = []
        ages = []
        future_entry_grad = []
        for index, (frame, target, raw) in enumerate(zip(frames, targets, raw_targets), 1):
            context = torch.no_grad() if index < GRAD_FROM else torch.enable_grad()
            with context:
                result = model.forward_frame(
                    frame['image'][None].to(device), frame['view'], [target], bootstrap=True)
                matcher, assignment = helper.match(result, target, frame['frame'])
                if index >= GRAD_FROM:
                    detection = helper.ignore_criterion(result.outputs, [raw], matcher=matcher)
                    source, destination = assignment
                    from .matcher import identity_targets
                    labels = identity_targets(target, destination, helper.identities)
                    reid, terms = helper.reid_loss(result.embeddings[source], labels)
                    quality, quality_terms = helper.local_quality(result, target, assignment,raw_target=raw)
                    loss = (sum(detection.values()) + reid
                            + reconstruction_config()['tracker_loss']['quality_weight'] * quality)
                    losses.append(loss)
                    result.stats['loss'] = float(loss.detach())
                    result.stats['reid_loss'] = float(reid.detach())
                    result.stats['quality_terms'] = {
                        key: float(value.detach()) if isinstance(value, torch.Tensor) else value
                        for key, value in quality_terms.items()}
                helper.update_sidecar(result, target, assignment)
                ages.extend(int(state.age) for state in result.emitted)
                if index > GRAD_FROM:
                    future_entry_grad.append(any(result.stats['entry_q_requires_grad']))
            if index < GRAD_FROM:
                model.lifecycle.tracks = [state.detached() for state in model.lifecycle.tracks]
            records.append({
                'frame': frame['frame'], 'loss': result.stats.get('loss'),
                'accepts': sum(event == 'accept' or event == 'recover' for event, _id in result.stats['events']),
                'births': sum(event == 'birth' for event, _id in result.stats['events']),
            })
        if len(losses) != WINDOW - GRAD_FROM + 1:
            raise RuntimeError('Writer window did not score every gradient frame')
        objective = torch.stack(losses).mean()
        return objective, records, {
            'ages': ages,
            'future_entry_has_grad': any(future_entry_grad),
            'write_calls': model.writer.write_calls,
        }
