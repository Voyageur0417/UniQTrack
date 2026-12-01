"""B adapter around the unmodified v1 six-layer decoder; no full-size query masking."""
import torch
from .response import foreground_topk
from .upstream import load_modules


class DynamicDecoder:
    def __init__(self, official_transformer, interaction):
        self.transformer = official_transformer
        self.interaction = interaction

    def __call__(self, features, k, track_queries, track_references, correction, targets=None):
        t = self.transformer
        if features[0].shape[0] != 1:
            raise ValueError('P0 variable-length adapter supports per-image batch=1')
        if t.learnt_init_query:
            raise RuntimeError('Locked official R50 content-derived query initialization required')
        memory, shapes, starts = t._get_encoder_input(features)
        # Regenerate same official anchors at actual feature shapes, avoiding eval-size cache mismatch.
        anchors, valid = t._generate_anchors(shapes, device=memory.device)
        output_memory = t.enc_output(valid.to(memory.dtype) * memory)
        logits = t.enc_score_head(output_memory)
        boxes_unact = t.enc_bbox_head(output_memory) + anchors
        selected = foreground_topk(logits, k)
        selected_queries = output_memory.gather(1, selected[..., None].expand(-1, -1, 256)).detach()[0]
        selected_refs = boxes_unact.gather(1, selected[..., None].expand(-1, -1, 4))
        encoder_boxes = selected_refs.sigmoid()
        encoder_logits = logits.gather(1, selected[..., None].expand(-1, -1, logits.shape[-1]))
        selected_refs = selected_refs.detach()
        det_pos = t.query_pos_head(selected_refs.sigmoid())[0]
        track_pos = t.query_pos_head(track_references.detach())
        det_queries, trk_queries = self.interaction(selected_queries, track_queries, correction,
                                                   det_pos, track_pos)
        queries = torch.cat((det_queries, trk_queries), 0)[None]
        load_modules()
        from src.zoo.rtdetr.utils import inverse_sigmoid
        refs = torch.cat((selected_refs, inverse_sigmoid(track_references.detach())[None]), 1)
        regular_count = k + len(track_queries)
        mask, meta = None, None
        if t.training and t.num_denoising > 0:
            if targets is None:
                raise ValueError('Training-only DN requires targets')
            from src.zoo.rtdetr.denoising import get_contrastive_denoising_training_group
            dn_q, dn_ref, mask, meta = get_contrastive_denoising_training_group(
                targets, t.num_classes, regular_count, t.denoising_class_embed,
                num_denoising=t.num_denoising, label_noise_ratio=t.label_noise_ratio,
                box_noise_scale=t.box_noise_scale)
            if dn_q is not None:
                queries, refs = torch.cat((dn_q, queries), 1), torch.cat((dn_ref, refs), 1)
        captured = []
        handle = t.decoder.layers[-1].register_forward_hook(lambda module, inputs, output: captured.append(output))
        try:
            boxes, scores = t.decoder(queries, refs, memory, shapes, starts, t.dec_bbox_head,
                                      t.dec_score_head, t.query_pos_head, attn_mask=mask)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError('All six official decoder layers must execute (eval_idx=-1)')
        dn_count = 0 if meta is None else meta['dn_num_split'][0]
        decoded_features = captured[-1][:, dn_count:]
        if meta is not None:
            dn_boxes, boxes = boxes.split(meta['dn_num_split'], dim=2)
            dn_scores, scores = scores.split(meta['dn_num_split'], dim=2)
        out = {'pred_boxes': boxes[-1], 'pred_logits': scores[-1]}
        if t.training and t.aux_loss:
            out['aux_outputs'] = t._set_aux_loss(scores[:-1], boxes[:-1])
            out['aux_outputs'].extend(t._set_aux_loss([encoder_logits], [encoder_boxes]))
            if meta is not None:
                out['dn_aux_outputs'] = t._set_aux_loss(dn_scores, dn_boxes)
                out['dn_meta'] = meta
        # Separate online processed length from training-only DN physical workload.
        stats = {'detection': k, 'retained_tracks': len(track_queries),
                 'processed': regular_count, 'interacted': int(correction.sum()),
                 'dn': dn_count, 'actual_decoder_length': queries.shape[1],
                 'layers_executed': len(t.decoder.layers)}
        return out, decoded_features[0], stats
