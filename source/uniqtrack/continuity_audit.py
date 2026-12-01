"""Read-only instrumentation for track propagation and lifecycle rejection causes."""
import hashlib
import torch
from .config import CFG
from .geometry import valid_boxes, iou


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def decision_cause(state, confidence, reliability, valid, accepted):
    if state == 'active' and reliability < CFG.reliability_low: return 'route_low'
    if not valid: return 'invalid_observation'
    if confidence < CFG.confidence: return 'confidence_below_0.5'
    if not accepted: return 'track_nms_suppressed'
    return 'recover' if state == 'inactive' else 'accept'


class DecoderAuditHooks:
    def __init__(self, tracker):
        self.tracker = tracker
        self.values = {}
        transformer = tracker.detector.decoder
        self.handles = [transformer.decoder.register_forward_pre_hook(self.before),
                        tracker.interaction.register_forward_pre_hook(self.before_interaction)]
        for index, layer in enumerate(transformer.decoder.layers):
            self.handles.append(layer.register_forward_hook(self.layer_hook(index)))

    def clear(self): self.values = {'layers': []}

    def before(self, module, args):
        self.values['decoder_args'] = args
        self.values['decoder_query'] = args[0].detach().clone()
        self.values['decoder_reference'] = args[1].detach().sigmoid().clone()

    def before_interaction(self, module, args):
        self.values['original_track_query'] = args[1].detach().clone()

    def layer_hook(self, index):
        def hook(module, args, output):
            score = self.tracker.detector.decoder.dec_score_head[index](output.detach())[0, :, 0].sigmoid()
            self.values['layers'].append(score)
        return hook

    def close(self):
        for handle in self.handles: handle.remove()


@torch.no_grad()
def record_track_outcomes(result, view, values, previous_states):
    records = []
    k = result.stats['detection']
    accepted = {e[1] for e in result.stats['events'] if e[0] in ('accept', 'recover')}
    for i, state in enumerate(result.entry):
        query = k+i
        box = result.original_outputs['pred_boxes'][0, query]
        confidence = float(result.original_outputs['pred_logits'][0, query, 0].sigmoid())
        reliability = float(result.reliability[i])
        valid = bool(valid_boxes(box) and torch.isfinite(result.features[query]).all() and torch.isfinite(result.embeddings[query]).all())
        original_query = values['original_track_query'][i]
        actual_query = values['decoder_query'][0, query]
        ref = values['decoder_reference'][0, query]
        expected_ref = view.boxes_to_view(state.ref_box)
        old = previous_states[state.track_id]
        assert torch.equal(state.q, old['q']) and torch.equal(state.ref_box, old['ref_box'])
        assert torch.equal(state.q, original_query)
        assert torch.allclose(ref, expected_ref, atol=1e-6, rtol=1e-6)
        if not bool(result.correction[i]): assert torch.equal(actual_query, original_query)
        effective_route = ('inactive_skip_extra_interaction' if state.state == 'inactive' else
            'low' if reliability < CFG.reliability_low else 'correction' if reliability < CFG.reliability_high else 'stable')
        records.append({'track_id': state.track_id, 'entry_state': state.state,
            'decoder_query_index': query, 'decoder_confidence': confidence,
            'confidence_by_layer': [float(v[query]) for v in values['layers']],
            'last_confidence': float(state.last_conf), 'reliability': reliability, 'effective_route': effective_route,
            'correction': bool(result.correction[i]), 'confidence_pass': confidence >= CFG.confidence,
            'track_nms_suppressed': valid and confidence >= CFG.confidence and state.track_id not in accepted
                and not (state.state == 'active' and reliability < CFG.reliability_low),
            'outcome_cause': decision_cause(state.state, confidence, reliability, valid, state.track_id in accepted),
            'reference_original': state.ref_box.tolist(), 'stored_box_original': state.stored_box.tolist(),
            'reference_decoder_view': ref.tolist(), 'reference_transform_error': float((ref-expected_ref).abs().max()),
            'kalman_prior': state.kalman_mean[:4].tolist(), 'kalman_covariance_diag': state.kalman_cov.diag().tolist(),
            'decoder_box_original': box.tolist(), 'decoder_box_view': result.outputs['pred_boxes'][0, query].tolist(),
            'decoder_vs_reference_iou': float(iou(box, state.ref_box)),
            'propagated_query_sha256': tensor_hash(state.q), 'previous_state_query_sha256': tensor_hash(old['q']),
            'interaction_delta_norm': float((actual_query-original_query).norm()),
            'query_propagation_error': float((original_query-old['q']).abs().max()),
            'inactive_count_before': state.inactive_count,
            'runtime_events': [e[0] for e in result.stats['events'] if e[1] == state.track_id]})
    return records


@torch.no_grad()
def same_image_feedback_controls(tracker, result, values):
    """Counterfactual decoder only. Never write altered outputs into lifecycle.

    Reuse exact image memory/query context at birth. Change accepted birth slots'
    content/reference independently. This is not a proposed runtime feature rule.
    """
    transformer = tracker.detector.decoder
    args = list(values['decoder_args'])
    births = [e[1] for e in result.stats['events'] if e[0] == 'birth']
    indices = [result.source_queries[t] for t in births]
    source_q, source_ref = args[0].clone(), args[1].clone()
    from .upstream import load_modules
    load_modules()
    from src.zoo.rtdetr.utils import inverse_sigmoid
    controls = []
    for mode in ['exact_replay', 'final_content_only', 'decoded_reference_only', 'final_content_and_reference']:
        q, ref = source_q.clone(), source_ref.clone()
        if 'content' in mode: q[0, indices] = result.features[indices]
        if 'reference' in mode: ref[0, indices] = inverse_sigmoid(result.outputs['pred_boxes'][0, indices])
        boxes, scores = transformer.decoder(q, ref, *args[2:])
        if mode == 'exact_replay':
            assert torch.equal(scores[-1], result.outputs['pred_logits'])
            assert torch.equal(boxes[-1], result.outputs['pred_boxes'])
        controls.append({'mode': mode, 'birth_ids': births, 'confidence': scores[-1, 0, indices, 0].sigmoid().tolist(),
            'decoder_boxes': boxes[-1, 0, indices].tolist(), 'formal_lifecycle_uses_this_control': False})
    # Appending, instead of replacing, matches the actual DetQ+TrackQ context.
    # Encoder-content variant is a diagnostic control, not a runtime proposal.
    for mode in ['append_encoder_content_decoded_reference', 'append_final_content_decoded_reference',
                 'append_final_content_initialized_interaction']:
        detection = source_q[0]
        tracks = source_q[0, indices] if mode == 'append_encoder_content_decoded_reference' else result.features[indices]
        if mode == 'append_final_content_initialized_interaction' and not result.stats['bootstrap']:
            states = [next(s for s in result.emitted if s.track_id == identity) for identity in births]
            kalman = torch.stack([tracker.lifecycle.kalman.predict(s.kalman_mean, s.kalman_cov)[0][:4] for s in states])
            r = tracker.reliability(tracks, torch.stack([s.last_conf for s in states]), tracks.new_tensor([s.age for s in states]),
                                    kalman, torch.stack([s.stored_box for s in states]))
            from .reliability import route
            detection, tracks = tracker.interaction(detection, tracks, route(r)[1],
                transformer.query_pos_head(source_ref.sigmoid())[0],
                transformer.query_pos_head(result.outputs['pred_boxes'][0, indices]))
        q = torch.cat((detection, tracks), 0)[None]
        ref = torch.cat((source_ref, inverse_sigmoid(result.outputs['pred_boxes'][:, indices])), 1)
        boxes, scores = transformer.decoder(q, ref, *args[2:])
        start = source_q.shape[1]
        controls.append({'mode': mode, 'birth_ids': births, 'confidence': scores[-1, 0, start:, 0].sigmoid().tolist(),
            'decoder_boxes': boxes[-1, 0, start:].tolist(), 'physical_decoder_queries': q.shape[1],
            'formal_lifecycle_uses_this_control': False})
    return {'scope': 'same_real_image_same_decoder_context_birth_slots_only_not_next_frame_online_results',
            'baseline_confidence': result.outputs['pred_logits'][0, indices, 0].sigmoid().tolist(),
            'content_input_norm': source_q[0, indices].norm(dim=-1).tolist(),
            'final_content_norm': result.features[indices].norm(dim=-1).tolist(), 'controls': controls}
