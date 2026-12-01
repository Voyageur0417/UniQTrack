"""Diagnostic routing candidates. Not used by the tracker or the loss.

A keeps the production rule: a low score blocks only an active accept.
B also blocks inactive recovery.
C uses a low validity score for both, and a low localization score only for the
current active accept. Thresholds stay at the existing 0.2 route and 0.5 metric
boundary. None of these is a deployable policy.
"""

PRODUCTION_LOW = 0.2


def route_action(state, case, policy):
    if case == 'keep' or case == 'ambiguous':
        return 'allow'
    if policy == 'A':
        return 'block_active' if state == 'active' else 'allow'
    if policy == 'B':
        return 'block_active' if state == 'active' else 'block_recover'
    if policy == 'C':
        if case == 'reject_strict':
            return 'block_active' if state == 'active' else 'block_recover'
        if case == 'unmatched_overlap' and state == 'active':
            return 'block_active'
        return 'allow'
    raise ValueError('Unknown diagnostic routing policy')
