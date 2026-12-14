"""Offline construction of the genuine native MOTIP classes, without legacy plugins."""
from pathlib import Path
import torch
import yaml
from torchvision.models import resnet50
from .compat import install_cpu_attention
from models.deformable_detr.backbone import BackboneBase, FrozenBatchNorm2d, Joiner
from models.deformable_detr.position_encoding import PositionEmbeddingSine
from models.deformable_detr.deformable_transformer import DeformableTransformer
from models.deformable_detr.deformable_detr import DeformableDETR, SetCriterion
from models.deformable_detr.matcher import HungarianMatcher
from models.motip.motip import MOTIP
from models.motip.trajectory_modeling import TrajectoryModeling
from models.motip.id_decoder import IDDecoder

MOTIP_ROOT = Path(__file__).resolve().parents[1] / 'MOTIP'


def load_native_config(path=None):
    path = Path(path) if path else Path(__file__).with_name('native_carla.yaml')
    cfg = yaml.safe_load(path.read_text())
    parent = cfg.get('SUPER_CONFIG_PATH')
    if parent:
        candidate = path.parent / parent
        if not candidate.is_file():
            candidate = MOTIP_ROOT / parent
        cfg = {**load_native_config(candidate), **cfg}
    return cfg


def build_native(config=None, checkpoint=None):
    c = load_native_config() if config is None else dict(config)
    if c['BACKBONE'] != 'resnet50' or c['DETR_TWO_STAGE'] or c['DETR_MASKS']:
        raise ValueError('FlowTraj Phase 1 requires native one-stage ResNet50 box MOTIP')
    if c['DETR_HIDDEN_DIM'] != 256 or c['FEATURE_DIM'] != 256 or c['DETR_NUM_FEATURE_LEVELS'] != 4 or c['ONLY_DETR']:
        raise ValueError('FlowTraj requires four 256-channel levels and the native ID decoder')
    if c['DETR_POSITION_EMBEDDING'] not in ('sine', 'v2'):
        raise ValueError('FlowTraj Phase 1 requires native sine positional embeddings')
    backbone = BackboneBase(resnet50(weights=None, norm_layer=FrozenBatchNorm2d,
                                    replace_stride_with_dilation=[False, False, c['DILATION']]),
                            c['LR'] * c['LR_BACKBONE_SCALE'] > 0, True)
    if c['DILATION']:
        backbone.strides[-1] //= 2
    backbone = Joiner(backbone, PositionEmbeddingSine(128, normalize=True))
    transformer = DeformableTransformer(
        d_model=256, nhead=c['DETR_NUM_HEADS'], num_encoder_layers=c['DETR_ENC_LAYERS'],
        num_decoder_layers=c['DETR_DEC_LAYERS'], dim_feedforward=c['DETR_DIM_FEEDFORWARD'],
        dropout=c['DETR_DROPOUT'], return_intermediate_dec=True, num_feature_levels=4,
        dec_n_points=c['DETR_DEC_N_POINTS'], enc_n_points=c['DETR_ENC_N_POINTS'])
    detr = DeformableDETR(backbone, transformer, c['NUM_CLASSES'], c['DETR_NUM_QUERIES'], 4,
                         c['DETR_AUX_LOSS'], c['DETR_WITH_BOX_REFINE'], False)
    motip = MOTIP(detr, 'deformable_detr', False,
                  TrajectoryModeling(256, c['FFN_DIM_RATIO'], c['FEATURE_DIM']),
                  IDDecoder(c['FEATURE_DIM'], c['ID_DIM'], c['FFN_DIM_RATIO'],
                            c['NUM_ID_DECODER_LAYERS'], c['HEAD_DIM'], c['NUM_ID_VOCABULARY'],
                            c['REL_PE_LENGTH'], c['USE_AUX_LOSS'], c['USE_SHARED_AUX_HEAD']))
    matcher = HungarianMatcher(c['DETR_SET_COST_CLASS'], c['DETR_SET_COST_BBOX'], c['DETR_SET_COST_GIOU'])
    weights = dict(loss_ce=c['DETR_CLS_LOSS_COEF'], loss_bbox=c['DETR_BBOX_LOSS_COEF'],
                   loss_giou=c['DETR_GIOU_LOSS_COEF'])
    if c['DETR_AUX_LOSS']:
        weights.update({f'{k}_{i}': v for i in range(c['DETR_DEC_LAYERS'] - 1) for k, v in list(weights.items())})
    criterion = SetCriterion(c['NUM_CLASSES'], matcher, weights, ['labels', 'boxes'], c['DETR_FOCAL_ALPHA'])
    if checkpoint is not None:
        load_native_weights(motip, checkpoint)
    return install_cpu_attention(motip), criterion


def load_native_weights(model, path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = payload.get('model', payload.get('state_dict', payload))
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    # Never silently drop legacy weights, mismatches, or vocabulary differences.
    return model.load_state_dict(state, strict=True)
