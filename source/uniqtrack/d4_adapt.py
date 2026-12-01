"""Fixed four-layer adaptation. The production six-layer decoder is not modified.

Trainable weights are the existing layer-4 classification head, the layer-4 box
head, the runtime ReID head, and the train-only ReID classifier. Encoder
requires_grad is left untouched. Encoder activations are detached after the
forward so the backward does not enter that path.

Lifecycle already detaches boxes before the next frame, and the stored query
feature does not depend on the exit heads. Frames 1–5 are no-grad and then
detached. Frames 6–8 carry per-frame losses. That is the BPTT boundary.
"""
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from torch import nn

from .dynamic_decoder import DynamicDecoder
from .matcher import IdentityMatcher, TrackIdentity, identity_targets
from .upstream import load_modules

DEPTH = 4
EXIT_INDEX = 3
WINDOW = 8
GRAD_FROM = 6
MAX_STEPS = 300
GT_LOSS_WEIGHT = 1.0
REID_LOSS_WEIGHT = 1.0
DISTILL_CLASS_WEIGHT = 0.1
DISTILL_BOX_WEIGHT = 0.1
DISTILL_HIDDEN_WEIGHT = 0.0
CLOSE_RECALL = 0.02
SPEED_DROP = 0.08
CASE_A = 'A_FIXED_DEPTH_WORTH_FURTHER_STUDY'
CASE_B = 'B_SCENE_DEPENDENT_QUALITY'
CASE_C = 'C_FASTER_BUT_QUALITY_NOT_RECOVERED'
CASE_D = 'D_TRAINING_OR_SPEED_FAILED'
_ORIGINAL_DECODE = DynamicDecoder.__call__
_FOUR_LAYER_TRANSFORMER = None
_FROZEN_MODULES = (nn.modules.batchnorm._BatchNorm, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)


def trainable_name(name):
    return (
        name.startswith('detector.decoder.dec_score_head.3.')
        or name.startswith('detector.decoder.dec_bbox_head.3.')
        or name.startswith('reid.')
    )


def apply_d4_modes(model):
    """Keep the encoder training flag. Stop BatchNorm and Dropout updates."""
    model.train()
    for module in model.modules():
        if isinstance(module, _FROZEN_MODULES):
            module.eval()
    if not model.detector.encoder.training:
        raise RuntimeError('Encoder training flag must stay on; do not call encoder.eval()')
    for module in model.modules():
        if isinstance(module, _FROZEN_MODULES) and module.training:
            raise RuntimeError('A BatchNorm or Dropout is still updating')


def decode_four(adapter, features, k, track_queries, track_references, correction, targets=None):
    """Execute decoder layers 0–3 only. Layers 4 and 5 are not called."""
    del targets
    transformer = adapter.transformer
    decoder = transformer.decoder
    if len(decoder.layers) != 6:
        raise RuntimeError('D4 adaptation expects the unchanged six-layer module')
    if features[0].shape[0] != 1:
        raise ValueError('D4 adaptation supports batch 1')
    features = [item.detach() for item in features]
    memory, shapes, starts = transformer._get_encoder_input(features)
    anchors, valid = transformer._generate_anchors(shapes, device=memory.device)
    output_memory = transformer.enc_output(valid.to(memory.dtype) * memory)
    logits = transformer.enc_score_head(output_memory)
    boxes_unact = transformer.enc_bbox_head(output_memory) + anchors
    from .response import foreground_topk
    selected = foreground_topk(logits, k)
    selected_queries = output_memory.gather(1, selected[..., None].expand(-1, -1, 256)).detach()[0]
    selected_refs = boxes_unact.gather(1, selected[..., None].expand(-1, -1, 4)).detach()
    det_pos = transformer.query_pos_head(selected_refs.sigmoid())[0]
    track_pos = transformer.query_pos_head(track_references.detach())
    det_queries, trk_queries = adapter.interaction(
        selected_queries, track_queries, correction, det_pos, track_pos)
    queries = torch.cat((det_queries, trk_queries), 0)[None]
    load_modules()
    from src.zoo.rtdetr.utils import inverse_sigmoid
    refs = torch.cat((selected_refs, inverse_sigmoid(track_references.detach())[None]), 1)
    ran, score_ran, box_ran = [], [], []
    handles = [
        layer.register_forward_hook(lambda module, inputs, output, index=index: ran.append(index))
        for index, layer in enumerate(decoder.layers)
    ]
    handles.extend(
        head.register_forward_hook(lambda module, inputs, output, index=index: score_ran.append(index))
        for index, head in enumerate(transformer.dec_score_head)
    )
    handles.extend(
        head.register_forward_hook(lambda module, inputs, output, index=index: box_ran.append(index))
        for index, head in enumerate(transformer.dec_bbox_head)
    )
    try:
        hidden = queries
        reference = refs.sigmoid()
        exit_hidden = exit_boxes = exit_logits = None
        for index, layer in enumerate(decoder.layers):
            if index >= DEPTH:
                break
            position = transformer.query_pos_head(reference)
            hidden = layer(hidden, reference.unsqueeze(2), memory, shapes, starts, None, None, position)
            boxes = torch.sigmoid(transformer.dec_bbox_head[index](hidden) + inverse_sigmoid(reference))
            if index == EXIT_INDEX:
                exit_hidden = hidden
                exit_boxes = boxes
                exit_logits = transformer.dec_score_head[EXIT_INDEX](hidden)
                break
            reference = boxes
    finally:
        for handle in handles:
            handle.remove()
    if ran != list(range(DEPTH)) or score_ran != [EXIT_INDEX] or box_ran != list(range(DEPTH)) or exit_logits is None:
        raise RuntimeError(f'D4 forward layers={ran} score_heads={score_ran} box_heads={box_ran}')
    stats = {
        'detection': k,
        'retained_tracks': len(track_queries),
        'processed': k + len(track_queries),
        'interacted': int(correction.sum()),
        'dn': 0,
        'actual_decoder_length': int(queries.shape[1]),
        'layers_executed': 6,
        'layers_run': DEPTH,
        'score_head_index': EXIT_INDEX,
        'diagnostic': 'D4_FIXED_DEPTH',
        'trained_depth_model': False,
    }
    return {'pred_boxes': exit_boxes, 'pred_logits': exit_logits}, exit_hidden[0], stats


@contextmanager
def use_four_layer_decoder(model):
    """Patch only this model's transformer. A teacher call keeps the six-layer path."""
    global _FOUR_LAYER_TRANSFORMER
    previous_call = DynamicDecoder.__call__
    previous_model = _FOUR_LAYER_TRANSFORMER
    _FOUR_LAYER_TRANSFORMER = model.detector.decoder

    def patched(self, features, k, track_queries, track_references, correction, targets=None):
        if self.transformer is not _FOUR_LAYER_TRANSFORMER:
            return _ORIGINAL_DECODE(self, features, k, track_queries, track_references, correction, targets)
        return decode_four(self, features, k, track_queries, track_references, correction, targets)

    DynamicDecoder.__call__ = patched
    try:
        yield
    finally:
        DynamicDecoder.__call__ = previous_call
        _FOUR_LAYER_TRANSFORMER = previous_model


def align_by_identity(student_assignment, teacher_assignment, keys):
    """Pair queries that both match the same GT identity. Slot order is not used."""
    def mapping(assignment):
        found = {}
        for query, gt_index in zip(*assignment):
            key = keys[int(gt_index)]
            if key is None or key in found:
                continue
            found[key] = int(query)
        return found

    student = mapping(student_assignment)
    teacher = mapping(teacher_assignment)
    shared = student.keys() & teacher.keys()
    return sorted((student[key], teacher[key]) for key in shared)


def distillation_loss(student_outputs, teacher_outputs, pairs):
    if not pairs or DISTILL_CLASS_WEIGHT == 0 and DISTILL_BOX_WEIGHT == 0:
        zero = student_outputs['pred_logits'].sum() * 0
        return zero, {'class': 0.0, 'box': 0.0, 'hidden': 0.0, 'pairs': 0}
    student_index = student_outputs['pred_logits'].new_tensor([item[0] for item in pairs], dtype=torch.long)
    teacher_index = student_outputs['pred_logits'].new_tensor([item[1] for item in pairs], dtype=torch.long)
    student_logits = student_outputs['pred_logits'][0, student_index]
    teacher_logits = teacher_outputs['pred_logits'][0, teacher_index].detach()
    probability = teacher_logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    prediction = student_logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    class_loss = (
        probability * (probability.log() - prediction.log())
        + (1 - probability) * ((1 - probability).log() - (1 - prediction).log())
    ).mean()
    box_loss = F.l1_loss(student_outputs['pred_boxes'][0, student_index], teacher_outputs['pred_boxes'][0, teacher_index].detach())
    total = DISTILL_CLASS_WEIGHT * class_loss + DISTILL_BOX_WEIGHT * box_loss
    return total, {
        'class': float(class_loss.detach()),
        'box': float(box_loss.detach()),
        'hidden': 0.0,
        'pairs': len(pairs),
    }


def match_outputs(criterion, identities, sidecar, result, target, frame):
    k = result.stats['detection']
    slots = [TrackIdentity(k + index, state.track_id, frame - state.age, sidecar.get(state.track_id))
             for index, state in enumerate(result.entry)]
    matcher = IdentityMatcher(criterion.matcher, k, [slots])
    return matcher, matcher(result.outputs, [target])[0]


def update_sidecar(sidecar, tracker, result, target, assignment):
    mapping = {int(query): target['train_keys'][int(gt_index)] for query, gt_index in zip(*assignment)}
    for state in tracker.lifecycle.tracks:
        if state.track_id not in sidecar:
            sidecar[state.track_id] = mapping.get(result.source_queries.get(state.track_id))
    alive = {state.track_id for state in tracker.lifecycle.tracks}
    return {key: value for key, value in sidecar.items() if key in alive}


def adaptation_case(speed, sequences):
    """Pre-registered cases. A bad 300-step result does not rule out a longer study."""
    faster = bool(speed['repeatable'])
    harmed = []
    close = []
    beats_unadapted = 0
    for item in sequences:
        recall_gap = item['t0_recall'] - item['t2_recall']
        identity_limit = item['t0_adjacent'] * 1.10 + 2
        severe = recall_gap > 0.05 or item['t2_adjacent'] > item['t0_adjacent'] * 1.25 + 5
        held = recall_gap <= CLOSE_RECALL and item['t2_adjacent'] <= identity_limit
        if severe:
            harmed.append(item['sequence'])
        if held:
            close.append(item['sequence'])
        if item['t2_recall'] + 0.005 >= item['t1_recall'] and item['t2_adjacent'] <= item['t1_adjacent'] * 1.10 + 2:
            beats_unadapted += 1
    if not faster:
        label = CASE_D
    elif len(close) == len(sequences) and beats_unadapted == len(sequences):
        label = CASE_A
    elif harmed and close:
        label = CASE_B
    elif harmed:
        label = CASE_C
    else:
        label = CASE_B
    return {
        'case': label,
        'faster': faster,
        'close_sequences': close,
        'harmed_sequences': harmed,
        'beats_unadapted': beats_unadapted,
        'dynamic_depth_authorized': False,
        'longer_training_not_ruled_out': label in (CASE_B, CASE_C, CASE_D),
        'paper_claim_supported': False,
        'thresholds': {'close_recall': CLOSE_RECALL, 'speed_drop': SPEED_DROP},
    }
