"""Bounded graph controller; a full real-sequence trainer is not yet implemented."""
from dataclasses import dataclass
from .upstream import reconstruction_config


@dataclass(frozen=True)
class FrameMeta:
    index: int
    sequence: str
    partition: str
    augmentation: str = 'none'


def validate_clip(frames):
    if len(frames) != 3:
        raise ValueError('Exactly three adjacent frames required')
    if len({(m.sequence,m.partition) for m in frames}) != 1 or frames[0].partition != 'train':
        raise ValueError('Three-frame clips must stay inside a TRAIN sequence/partition')
    if [m.index for m in frames] != list(range(frames[0].index,frames[0].index+3)):
        raise ValueError('Non-adjacent clip is not allowed')
    if frames[0].augmentation != frames[1].augmentation or frames[2].augmentation != 'none':
        raise ValueError('Frames 1/2 share augmentation; frame 3 is unaugmented')


def three_frame_objective(loss2, loss3):
    """Each frame loss already contains L_RTDETR + L_ReID + .5 L_v."""
    return reconstruction_config()['tracker_loss']['frame_average']*(loss2+loss3)


def set_reid_epoch(head, epoch):
    if epoch < 1:
        raise ValueError('Epochs use one-based indexing')
    head.requires_grad_(epoch >= 4)
