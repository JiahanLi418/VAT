# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
import pdb

import torch
import torch.nn.functional as F
from torch import nn

from fastreid.config import configurable
from fastreid.modeling.backbones import build_backbone
from fastreid.modeling.heads import build_heads
from fastreid.modeling.losses import *
from .build import META_ARCH_REGISTRY


@META_ARCH_REGISTRY.register()
class Baseline_VAT(nn.Module):
    """
    Baseline architecture. Any models that contains the following two components:
    1. Per-image feature extraction (aka backbone)
    2. Per-image feature aggregation and loss computation
    """

    @configurable
    def __init__(
            self,
            *,
            backbone,
            heads,
            view_heads,
            pixel_mean,
            pixel_std,
            loss_kwargs=None
    ):
        """
        NOTE: this interface is experimental.

        Args:
            backbone:
            heads:
            view_heads:
            pixel_mean:
            pixel_std:
        """
        super().__init__()
        self.backbone = backbone

        self.heads = heads
        self.view_heads = view_heads
        self.loss_kwargs = loss_kwargs

        self.register_buffer('pixel_mean', torch.Tensor(pixel_mean).view(1, -1, 1, 1), False)
        self.register_buffer('pixel_std', torch.Tensor(pixel_std).view(1, -1, 1, 1), False)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        heads = build_heads(cfg)

        feat_dim = cfg.MODEL.BACKBONE.FEAT_DIM  # 768
        view_feat_dim = feat_dim * 8            # 6144 = 8 * 768
        cfg0 = cfg.clone()
        if cfg0.is_frozen(): cfg0.defrost()
        cfg0.MODEL.HEADS.NUM_CLASSES = 2
        cfg0.MODEL.BACKBONE.FEAT_DIM = view_feat_dim
        view_heads = build_heads(cfg0)
        cfg0 = cfg.clone()

        return {
            'backbone': backbone,
            'heads': heads,
            'view_heads': view_heads,
            'pixel_mean': cfg.MODEL.PIXEL_MEAN,
            'pixel_std': cfg.MODEL.PIXEL_STD,
            'loss_kwargs':
                {
                    # loss name
                    'loss_names': cfg.MODEL.LOSSES.NAME,

                    # loss hyperparameters
                    'ce': {
                        'eps': cfg.MODEL.LOSSES.CE.EPSILON,
                        'alpha': cfg.MODEL.LOSSES.CE.ALPHA,
                        'scale': cfg.MODEL.LOSSES.CE.SCALE,
                    },
                    'tri': {
                        'margin': cfg.MODEL.LOSSES.TRI.MARGIN,
                        'norm_feat': cfg.MODEL.LOSSES.TRI.NORM_FEAT,
                        'hard_mining': cfg.MODEL.LOSSES.TRI.HARD_MINING,
                        'scale': cfg.MODEL.LOSSES.TRI.SCALE
                    },
                    'circle': {
                        'margin': cfg.MODEL.LOSSES.CIRCLE.MARGIN,
                        'gamma': cfg.MODEL.LOSSES.CIRCLE.GAMMA,
                        'scale': cfg.MODEL.LOSSES.CIRCLE.SCALE
                    },
                    'cosface': {
                        'margin': cfg.MODEL.LOSSES.COSFACE.MARGIN,
                        'gamma': cfg.MODEL.LOSSES.COSFACE.GAMMA,
                        'scale': cfg.MODEL.LOSSES.COSFACE.SCALE
                    },
                    'view_lambda': cfg.MODEL.LOSSES.CE.VIEW_LAMBDA,
                    'view_orth_lambda': cfg.MODEL.LOSSES.CE.VIEW_ORTH_LAMBDA,

                }
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        images = self.preprocess_image(batched_inputs)
        if 'camids' in batched_inputs.keys():
            camids = batched_inputs['camids']
        else:
            camids = 0
        if 'viewids' in batched_inputs.keys():
            view = batched_inputs['viewids']
            view1_index = [index for index, content in enumerate(view) if content == 'Aerial']
            view2_index = [index for index, content in enumerate(view) if content == 'Ground']

        backbone_outs = self.backbone(images, camids)
        global_feats    = backbone_outs['global']          # [B, D, 1, 1]
        view_feats      = backbone_outs['view']            # [B, D, 1, 1]
        view_classify=backbone_outs['raw_view']        # [B, D, 1, 1]
        if self.training:
            assert "targets" in batched_inputs, "Person ID annotation are missing in training!"
            targets = batched_inputs["targets"]

            temp = torch.zeros((targets.shape[0])).long().to(targets.device)
            temp[view1_index] = 1
            targets_view = temp

            # PreciseBN flag, When do preciseBN on different dataset, the number of classes in new dataset
            # may be larger than that in the original dataset, so the circle/arcface will
            # throw an error. We just set all the targets to 0 to avoid this problem.
            if targets.sum() < 0: targets.zero_()

            global_outputs    = self.heads(global_feats, targets)
            view_outputs      = self.heads(view_feats, targets)
            view_classify_outputs = self.view_heads(view_classify, targets_view)

            losses = self.losses(global_outputs, view_outputs,view_classify_outputs, targets,targets_view,backbone_outs)
            return losses
        else:
            global_outputs    = self.heads(global_feats)
            view_outputs      = self.heads(view_feats)
            outputs = torch.cat((global_outputs, view_outputs), dim=1)
            return outputs

    def preprocess_image(self, batched_inputs):
        """
        Normalize and batch the input images.
        """
        if isinstance(batched_inputs, dict):
            images = batched_inputs['images']
        elif isinstance(batched_inputs, torch.Tensor):
            images = batched_inputs
        else:
            raise TypeError("batched_inputs must be dict or torch.Tensor, but get {}".format(type(batched_inputs)))

        images.sub_(self.pixel_mean).div_(self.pixel_std)
        return images

    def losses(self, global_outputs, view_outputs, view_classify_outputs, gt_labels, gt_labels_view,backbone_outs):
        """
        Compute loss from modeling's outputs.
        All three features share the same head, each computing the same loss independently.
        """
        # model predictions
        # fmt: off
        global_cls_logits = global_outputs['pred_class_logits'].detach()
        global_cls        = global_outputs['cls_outputs']
        global_feat       = global_outputs['features']

        view_cls          = view_outputs['cls_outputs']
        view_feat         = view_outputs['features']

        view_classify_cls = view_classify_outputs['cls_outputs']
        # fmt: on
        orth_tensor=backbone_outs['seq_view']  # [B, N, D]



        # Log prediction accuracy
        log_accuracy(global_cls_logits, gt_labels)

        loss_dict = {}
        loss_names = self.loss_kwargs['loss_names']
        view_orth_lambda = self.loss_kwargs['view_orth_lambda']
        view_lambda = self.loss_kwargs['view_lambda']
        loss_dict['loss_orth'] = semantic_orthogonal_loss(orth_tensor) * view_orth_lambda
        # loss_dict['loss_orth'] =repulsion_potential_loss(orth_tensor) * view_orth_lambda
        if 'CrossEntropyLoss' in loss_names:
            ce_kwargs = self.loss_kwargs.get('ce')
            loss_dict['loss_cls_global'] = cross_entropy_loss(
                global_cls, gt_labels,
                ce_kwargs.get('eps'), ce_kwargs.get('alpha')
            ) * ce_kwargs.get('scale')
            loss_dict['loss_cls_view'] = cross_entropy_loss(
                view_cls, gt_labels,
                ce_kwargs.get('eps'), ce_kwargs.get('alpha')
            ) * ce_kwargs.get('scale')
            loss_dict['loss_cls_view_classify'] = cross_entropy_loss(
                view_classify_cls, gt_labels_view,
                ce_kwargs.get('eps'), ce_kwargs.get('alpha')
            ) * ce_kwargs.get('scale') * view_lambda

        if 'TripletLoss' in loss_names:
            tri_kwargs = self.loss_kwargs.get('tri')
            loss_dict['loss_triplet_global'] = triplet_loss(
                global_feat, gt_labels,
                tri_kwargs.get('margin'), tri_kwargs.get('norm_feat'),
                tri_kwargs.get('hard_mining')
            ) * tri_kwargs.get('scale')
            loss_dict['loss_triplet_view'] = triplet_loss(
                view_feat, gt_labels,
                tri_kwargs.get('margin'), tri_kwargs.get('norm_feat'),
                tri_kwargs.get('hard_mining')
            ) * tri_kwargs.get('scale')


        if 'CircleLoss' in loss_names:
            circle_kwargs = self.loss_kwargs.get('circle')
            loss_dict['loss_circle_global'] = pairwise_circleloss(
                global_feat, gt_labels,
                circle_kwargs.get('margin'), circle_kwargs.get('gamma')
            ) * circle_kwargs.get('scale')
            loss_dict['loss_circle_view'] = pairwise_circleloss(
                view_feat, gt_labels,
                circle_kwargs.get('margin'), circle_kwargs.get('gamma')
            ) * circle_kwargs.get('scale')
            loss_dict['loss_circle_enh'] = pairwise_circleloss(
                enh_feat, gt_labels,
                circle_kwargs.get('margin'), circle_kwargs.get('gamma')
            ) * circle_kwargs.get('scale')

        if 'Cosface' in loss_names:
            cosface_kwargs = self.loss_kwargs.get('cosface')
            loss_dict['loss_cosface_global'] = pairwise_cosface(
                global_feat, gt_labels,
                cosface_kwargs.get('margin'), cosface_kwargs.get('gamma'),
            ) * cosface_kwargs.get('scale')
            loss_dict['loss_cosface_view'] = pairwise_cosface(
                view_feat, gt_labels,
                cosface_kwargs.get('margin'), cosface_kwargs.get('gamma'),
            ) * cosface_kwargs.get('scale')
            loss_dict['loss_cosface_enh'] = pairwise_cosface(
                enh_feat, gt_labels,
                cosface_kwargs.get('margin'), cosface_kwargs.get('gamma'),
            ) * cosface_kwargs.get('scale')

        return loss_dict
import torch
import torch.nn.functional as F

def semantic_orthogonal_loss(x, eps=1e-8):
    """
    Apply orthogonality / decorrelation constraint on (B, N, D) tensor
    to encourage the N vectors to be semantically separated.
    
    Args:
        x: Tensor, shape (B, N, D)
        eps: small constant to prevent division by zero
    
    Returns:
        loss: scalar Tensor
    """
    B, N, D = x.shape
    
    # 1. L2 normalize: map each vector to unit sphere so that inner product equals cosine similarity
    x_norm = F.normalize(x, p=2, dim=-1, eps=eps)  # (B, N, D)
    
    # 2. Compute Gram matrix (similarity matrix): (B, N, D) @ (B, D, N) -> (B, N, N)
    sim_matrix = torch.bmm(x_norm, x_norm.transpose(1, 2))  # (B, N, N)
    
    # 3. Create mask to keep only off-diagonal elements (ignore self-similarity)
    mask = torch.eye(N, dtype=torch.bool, device=x.device).unsqueeze(0)  # (1, N, N)
    
    # 4. Penalize the squared sum of off-diagonal elements (can also use |sim|)
    # Normalize by B * N * (N-1) to make loss scale invariant to batch size and N
    loss = sim_matrix.masked_fill(mask, 0.0).pow(2).sum() / (B * N * (N - 1) + eps)
    
    return loss

def repulsion_potential_loss(x, eps=1e-8):
    """
    Apply repulsion potential on (B, N, D) features: encourage N tokens to repel each other (without normalization).
    """
    B, N, D = x.shape

    # Compute NxN Euclidean distance matrix per sample (B, N, N)
    x_norm_sq = x.pow(2).sum(dim=-1, keepdim=True)              # (B, N, 1)
    # Squared distance matrix: ||xi - xj||^2 = ||xi||^2 + ||xj||^2 - 2*xi·xj
    dist_sq = x_norm_sq + x_norm_sq.transpose(1, 2) \
              - 2 * torch.bmm(x, x.transpose(1, 2))            # (B, N, N)
    dist = torch.sqrt(F.relu(dist_sq) + eps)                   # (B, N, N), ensure non-negative

    # Mask out diagonal entries (self-self)
    mask = torch.eye(N, dtype=torch.bool, device=x.device).unsqueeze(0)
    dist = dist.masked_fill(mask, float('inf'))

    # Repulsion potential: 1/d^2, farther distance yields smaller loss
    loss = (1.0 / (dist.pow(2) + eps)).sum() / (B * N * (N - 1))
    return loss    