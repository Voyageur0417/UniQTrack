"""Research candidate for Interaction ALL.

Paper-faithful routing remains route(reliability) mid-band AND active.
ALL ignores reliability and sends every active track into the existing
SelectiveInteraction module. It is not selective routing and it does not
change that module's attention definition.
"""
import torch
from .reliability import route

POLICIES = ('off', 'all')


def correction_mask(active, reliability, policy):
    if active.shape != reliability.shape:
        raise ValueError('Active mask and reliability must describe the same tracks')
    if policy == 'off':
        return route(reliability)[1] & active
    if policy == 'all':
        return active.clone()
    raise ValueError('interaction policy must be off or all')


def paired_interaction(module, detection, tracks, active):
    """ON and OFF from identical tensors. Neither call may rewrite the inputs."""
    detection = detection.detach().clone()
    tracks = tracks.detach().clone()
    active = active.detach().clone()
    before_d, before_t = detection.clone(), tracks.clone()
    ones = torch.ones(active.shape, device=active.device, dtype=torch.float32)
    off_mask = correction_mask(active, ones, 'off')
    on_mask = correction_mask(active, ones, 'all')
    was_training = module.training
    module.eval()
    try:
        off = module(detection.clone(), tracks.clone(), off_mask)
        on = module(detection.clone(), tracks.clone(), on_mask)
    finally:
        module.train(was_training)
    if not (detection.equal(before_d) and tracks.equal(before_t)):
        raise RuntimeError('Counterfactual interaction rewrote the shared inputs')
    return {'off': off, 'on': on, 'off_mask': off_mask, 'on_mask': on_mask}


def b1_authorizes_routing(development, locked):
    """Fixed before looking at this run. True only if dev improves and locked is not harmed.

    development and locked values are online track FP, TP, and birth-continuation counts.
    A static score curve cannot authorize routing.
    """
    dev_ok = _improved(development['b0'], development['b1'])
    locked_harm = any(_harmed(item['b0'], item['b1']) for item in locked)
    locked_gain = any(_improved(item['b0'], item['b1']) for item in locked)
    return {
        'development_improved': dev_ok,
        'locked_harmed': locked_harm,
        'locked_improved': locked_gain,
        'routing_authorized': bool(dev_ok and not locked_harm),
        'situation': _situation(dev_ok, locked_harm, locked_gain),
    }


def _improved(b0, b1):
    if b1['tp'] < 0.98 * b0['tp']:
        return False
    if b1['birth_continuation_fp'] > b0['birth_continuation_fp']:
        return False
    return b1['track_fp'] <= 0.95 * b0['track_fp']


def _harmed(b0, b1):
    if b1['tp'] < 0.98 * b0['tp']:
        return True
    if b0['tp'] + b0['fn'] == 0 or b1['tp'] + b1['fn'] == 0:
        return True
    recall0 = b0['tp'] / (b0['tp'] + b0['fn'])
    recall1 = b1['tp'] / (b1['tp'] + b1['fn'])
    if recall0 - recall1 > 0.01:
        return True
    return b1['track_fp'] > 1.05 * b0['track_fp']


def _situation(dev_ok, locked_harm, locked_gain):
    if dev_ok and locked_harm:
        return 'D_generalization_failure'
    if dev_ok and not locked_harm:
        return 'A_interaction_all_preliminary'
    if locked_gain and not dev_ok:
        return 'D_generalization_failure'
    return 'C_interaction_all_not_helpful'
