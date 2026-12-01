"""Diagnostic early exit. The vendor decoder and DynamicDecoder defaults stay in place.

D3 and D4 borrow the exit layer's own auxiliary heads. They are not trained
early-exit models. A repeatable network-forward drop is 10 percent with
non-overlapping round means, the same bar that query-count reduction missed.
"""
from contextlib import contextmanager
import torch
from .decoder_profile import repeatable_drop
from .dynamic_decoder import DynamicDecoder
from .upstream import load_modules

DEPTHS = (6, 4, 3)
DET_Q = 500
TRACK_Q = 64
REPEATABLE_DROP = 0.10
PRESENT = 'DEPTH_ELASTICITY_PRESENT'
ABSENT = 'DEPTH_ELASTICITY_ABSENT_PAUSE'
INCONCLUSIVE = 'DEPTH_ELASTICITY_INCONCLUSIVE'
UNADAPTED = 'UNADAPTED_EARLY_EXIT_DIAGNOSTIC'
_ORIGINAL_DECODE = DynamicDecoder.__call__


def depth_index(depth):
    if depth not in DEPTHS:
        raise ValueError('Diagnostic depth must be 6, 4, or 3')
    return depth - 1


def depth_decision(network_cells):
    """Decide from network-forward CUDA means. Quality is not an input."""
    by_depth = {item['depth']: item for item in network_cells}
    if set(by_depth) != set(DEPTHS):
        raise ValueError('Network decision needs D6, D4, and D3')
    d6 = by_depth[6]
    compared = {str(depth): repeatable_drop(by_depth[depth], d6, REPEATABLE_DROP) for depth in (4, 3)}
    present = any(item['repeatable'] for item in compared.values())
    absent = all(item['no_measured_drop'] for item in compared.values())
    if present:
        label = PRESENT
    elif absent:
        label = ABSENT
    else:
        label = INCONCLUSIVE
    return {
        'label': label,
        'pause_decoder_adaptive_compute': label == ABSENT,
        'elasticity_greater_than_query_reduction': present,
        'query_reduction_reference': 'H1-R1B found no repeatable 10 percent decoder or network drop',
        'start_training': False,
        'paper_claim_supported': False,
        'quality_can_close_direction': False,
        'compared_to_d6': compared,
        'threshold': REPEATABLE_DROP,
    }


def _decode_until(adapter, features, k, track_queries, track_references, correction, targets, depth):
    """Run the existing decoder loop, stopping at an earlier eval index."""
    t = adapter.transformer
    decoder = t.decoder
    if features[0].shape[0] != 1:
        raise ValueError('Depth diagnostic supports batch 1')
    if t.learnt_init_query:
        raise RuntimeError('Locked official query initialization required')
    if decoder.eval_idx != depth_index(depth):
        raise RuntimeError('Early exit was not pointed at the requested layer')
    memory, shapes, starts = t._get_encoder_input(features)
    anchors, valid = t._generate_anchors(shapes, device=memory.device)
    output_memory = t.enc_output(valid.to(memory.dtype) * memory)
    logits = t.enc_score_head(output_memory)
    boxes_unact = t.enc_bbox_head(output_memory) + anchors
    from .response import foreground_topk
    selected = foreground_topk(logits, k)
    selected_queries = output_memory.gather(1, selected[..., None].expand(-1, -1, 256)).detach()[0]
    selected_refs = boxes_unact.gather(1, selected[..., None].expand(-1, -1, 4)).detach()
    det_pos = t.query_pos_head(selected_refs.sigmoid())[0]
    track_pos = t.query_pos_head(track_references.detach())
    det_queries, trk_queries = adapter.interaction(selected_queries, track_queries, correction, det_pos, track_pos)
    queries = torch.cat((det_queries, trk_queries), 0)[None]
    load_modules()
    from src.zoo.rtdetr.utils import inverse_sigmoid
    refs = torch.cat((selected_refs, inverse_sigmoid(track_references.detach())[None]), 1)
    ran = []
    captured = []
    watches = []
    for index, layer in enumerate(decoder.layers):
        watches.append(layer.register_forward_hook(lambda module, inputs, output, index=index: ran.append(index)))
    watches.append(decoder.layers[depth - 1].register_forward_hook(
        lambda module, inputs, output: captured.append(output)))
    try:
        boxes, scores = decoder(queries, refs, memory, shapes, starts, t.dec_bbox_head,
                                t.dec_score_head, t.query_pos_head, attn_mask=None)
    finally:
        for handle in watches:
            handle.remove()
    if ran != list(range(depth)):
        raise RuntimeError(f'Depth diagnostic executed layers {ran}')
    if len(captured) != 1:
        raise RuntimeError('Exit-layer features were not captured once')
    out = {'pred_boxes': boxes[-1], 'pred_logits': scores[-1]}
    stats = {
        'detection': k,
        'retained_tracks': len(track_queries),
        'processed': k + len(track_queries),
        'interacted': int(correction.sum()),
        'dn': 0,
        'actual_decoder_length': queries.shape[1],
        'layers_executed': len(decoder.layers),
        'layers_run': depth,
        'score_head_index': depth - 1,
        'diagnostic': UNADAPTED,
        'trained_depth_model': False,
    }
    return out, captured[-1][0], stats


def diagnostic_decode(adapter, features, k, track_queries, track_references, correction, targets=None, depth=6):
    """D6 calls the production adapter. D4 and D3 restore eval_idx before returning."""
    decoder = adapter.transformer.decoder
    if depth == 6:
        if decoder.eval_idx != decoder.num_layers - 1:
            raise RuntimeError('D6 diagnostic must keep the default last-layer exit')
        output = _ORIGINAL_DECODE(adapter, features, k, track_queries, track_references, correction, targets)
        out, features_out, stats = output
        stats = dict(stats)
        stats['layers_run'] = 6
        stats['score_head_index'] = decoder.num_layers - 1
        stats['diagnostic'] = 'PRODUCTION_D6'
        stats['trained_depth_model'] = False
        return out, features_out, stats
    saved = decoder.eval_idx
    decoder.eval_idx = depth_index(depth)
    try:
        return _decode_until(adapter, features, k, track_queries, track_references, correction, targets, depth)
    finally:
        decoder.eval_idx = saved


@contextmanager
def use_diagnostic_depth(depth):
    """Route production calls through the diagnostic only while this block is active."""
    if depth == 6:
        yield
        return
    def patched(self, features, k, track_queries, track_references, correction, targets=None):
        return diagnostic_decode(self, features, k, track_queries, track_references, correction, targets, depth)

    DynamicDecoder.__call__ = patched
    try:
        yield
    finally:
        DynamicDecoder.__call__ = _ORIGINAL_DECODE


def interface_facts(transformer):
    decoder = transformer.decoder
    return {
        'num_layers': int(decoder.num_layers),
        'eval_idx': int(decoder.eval_idx),
        'default_exit_is_last_layer': int(decoder.eval_idx) == int(decoder.num_layers) - 1,
        'score_heads': len(transformer.dec_score_head),
        'bbox_heads': len(transformer.dec_bbox_head),
        'deployed_eval_reads_one_score_head': True,
        'production_adapter_requires_last_layer': True,
        'intermediate_heads_are_auxiliary': True,
        'early_exit_is_trained_model': False,
    }
