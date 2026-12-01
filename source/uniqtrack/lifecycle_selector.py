"""Explicit lifecycle switch. The default remains production finish_frame.

VectorizedLifecycle only replaces the already-checked finish step. It does not
change NMS thresholds, Kalman, birth, accept, recover, expire, or requires_grad.
"""
from .lifecycle_candidate import finish_frame_vectorized

LEGACY = 'legacy'
VECTORIZED = 'vectorized'


class LegacyLifecycle:
    """Calls the live Lifecycle.finish_frame, including any test monkeypatch."""

    def __call__(self, lifecycle, observations, detections, reliability):
        return lifecycle.finish_frame(observations, detections, reliability)


class VectorizedLifecycle:
    """Opt-in batched decisions. Not the production default."""

    def __call__(self, lifecycle, observations, detections, reliability):
        return finish_frame_vectorized(lifecycle, observations, detections, reliability)


IMPLEMENTATIONS = {
    LEGACY: LegacyLifecycle(),
    VECTORIZED: VectorizedLifecycle(),
}


def apply_lifecycle(lifecycle, observations, detections, reliability, impl=LEGACY):
    if impl not in IMPLEMENTATIONS:
        raise ValueError('lifecycle implementation must be legacy or vectorized')
    return IMPLEMENTATIONS[impl](lifecycle, observations, detections, reliability)
