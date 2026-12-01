"""Official v1 model/criterion with an isolated, documented data API compatibility copy."""
import importlib
import inspect
import sys
from pathlib import Path
import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SOURCE = ROOT / 'upstream/RT-DETR/rtdetr_pytorch'
SOURCE = ROOT / 'vendor/rtdetr_v1_compat'


def reconstruction_config():
    with (ROOT/'configs/p0_r1.yaml').open() as stream:
        return yaml.safe_load(stream)


def official_weights(path=None):
    weights = torch.load(path or ROOT/'checkpoints/rtdetr_r50vd_6x_coco_from_paddle.pth',
                         map_location='cpu', weights_only=True)
    if 'ema' in weights:
        return weights['ema']['module']
    return weights.get('model', weights)


def load_modules():
    if 'src.zoo.rtdetr.rtdetr_decoder' in sys.modules:
        return
    sys.path.insert(0, str(SOURCE))
    imported = importlib.import_module('src')
    if Path(imported.__file__).resolve() != (SOURCE/'src/__init__.py').resolve():
        raise RuntimeError('A different src package is already loaded; use a fresh process')


def merged_config():
    load_modules()
    from src.core import load_config
    return load_config(str(SOURCE / 'configs/rtdetr/rtdetr_r50vd_6x_coco.yml'), {})


def build_detector():
    """Same official architecture. Skip redundant ImageNet download before strict COCO load."""
    load_modules()
    from src.nn.backbone.presnet import PResNet
    from src.zoo.rtdetr.hybrid_encoder import HybridEncoder
    from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
    from src.zoo.rtdetr.rtdetr import RTDETR
    cfg = merged_config()
    def params(cls, name):
        return {k: v for k, v in cfg[name].items() if k in inspect.signature(cls).parameters}
    backbone_args = params(PResNet, 'PResNet')
    backbone_args['pretrained'] = False
    decoder_args = params(RTDETRTransformer, 'RTDETRTransformer')
    decoder_args['num_classes'] = cfg['num_classes']
    model = RTDETR(PResNet(**backbone_args), HybridEncoder(**params(HybridEncoder, 'HybridEncoder')),
                   RTDETRTransformer(**decoder_args), multi_scale=cfg['RTDETR']['multi_scale'])
    return model


def build_matcher():
    load_modules()
    from src.zoo.rtdetr.matcher import HungarianMatcher
    mc = dict(reconstruction_config()['detector_loss']['matcher'])
    return HungarianMatcher(**mc)


def build_criterion():
    load_modules()
    from src.zoo.rtdetr.rtdetr_criterion import SetCriterion
    cfg = reconstruction_config()['detector_loss']
    options = {key: cfg[key] for key in ('weight_dict','losses','alpha','gamma','num_classes')}
    return SetCriterion(build_matcher(), **options)
