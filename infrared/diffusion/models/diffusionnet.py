import math
import random
from typing import List
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch import nn
from yolox.models.yolo_pafpn import YOLOPAFPN
from .diffusion_head import DiffusionHead
from .depth_condition import DepthConditionAdapter, MultiScaleDepthConditionAdapter
from yolox.models.network_blocks import BaseConv

class DiffusionNet(nn.Module):
    """
    Implement DiffusionNet
    """

    def __init__(
        self,
        backbone=None,
        head=None,
        act="silu",
        use_depth=False,
        depth_cond_drop_prob=0.0,
        depth_zero_prob=0.0,
        depth_random_prob=0.0,
        depth_shuffle_prob=0.0,
        depth_adapter_type="single",
    ):
        super().__init__()
        self.backbone=backbone
        self.head=head
        self.use_depth = use_depth
        self.depth_cond_drop_prob = depth_cond_drop_prob
        self.depth_zero_prob = depth_zero_prob
        self.depth_random_prob = depth_random_prob
        self.depth_shuffle_prob = depth_shuffle_prob
        self.depth_adapter_type = depth_adapter_type
        self.projs=nn.ModuleList()
        in_channels=backbone.in_channels
        for i in range(len(in_channels)):
            self.projs.append(
                BaseConv(
                    in_channels=int(in_channels[i] * head.width),
                    out_channels=int(head.hidden_dim),
                    ksize=1,
                    stride=1,
                    act=act,
                ))
        if use_depth and depth_adapter_type == "multiscale":
            self.depth_adapter = MultiScaleDepthConditionAdapter(head.hidden_dim, act=act)
        elif use_depth:
            self.depth_adapter = DepthConditionAdapter(head.hidden_dim, act=act)
        else:
            self.depth_adapter = None

    def forward(self, x, targets=(None,None),random_flip=False,input_size=None,depth=None):
        # fpn output content features of [dark3, dark4, dark5]
        # x format (pre_imgs,cur_imgs) (B,C,H,W)
        # targets format (pre_targets,cur_targets) (B,N,5) class cx cy w h
        pre_imgs,cur_imgs=x
        pre_targets,cur_targets=targets
        mate_info=(pre_imgs.shape,pre_imgs.device,pre_imgs.dtype)
        bs,_,_,_=mate_info[0]
        if cur_imgs is None:
            x_input=pre_imgs
        else:
            x_input=torch.cat([pre_imgs,cur_imgs],dim=0)

        fpn_outs = self.backbone(x_input)
        flip_mode=False
        if random_flip and torch.randn((1,1))[0]>0.5:
            flip_mode=True
        pre_features,cur_features=[],[]
        
        projected_outs = [proj(x_out) for proj, x_out in zip(self.projs, fpn_outs)]
        depth_residuals = self._depth_residuals(depth, projected_outs, bs, cur_imgs is None)

        for level_idx,l_feat in enumerate(projected_outs):
            if depth_residuals is not None:
                l_feat = l_feat + depth_residuals[level_idx]
            if cur_imgs is None:
                pre_features.append(l_feat)
                if flip_mode:
                    cur_features.append(torch.flip(l_feat,dims=[3]))
                else:
                    cur_features.append(l_feat.clone())
            else:
                pre_l_feat,cur_l_feat=l_feat.split(bs,dim=0)
                pre_features.append(pre_l_feat)
                cur_features.append(cur_l_feat)

        features=(pre_features,cur_features)

        if self.training:
            assert pre_targets is not None
            if cur_targets is None:
                cur_targets=pre_targets.clone()
                if flip_mode:
                    nlabels=(cur_targets.sum(-1)>0).sum(-1)
                    for idx,nlabel in enumerate(nlabels):
                        cur_targets[idx,:nlabel,1]=input_size[1]-cur_targets[idx,:nlabel,1]
            loss_dict = self.head(
                features,mate_info,targets=torch.cat([pre_targets,cur_targets],dim=0),depth=depth)
            if 'total_loss' not in loss_dict:
                loss_dict['total_loss']=sum(loss_dict.values())
            outputs=loss_dict
            return outputs
        else:  
            outputs = self.head(features,mate_info,targets=pre_targets,depth=depth)

        return outputs

    def _depth_residuals(self, depth, projected_outs, batch_size, single_image_mode):
        if not self.use_depth or self.depth_adapter is None or depth is None:
            return None
        if self.training and self.depth_cond_drop_prob > 0 and torch.rand((1,), device=projected_outs[0].device)[0] < self.depth_cond_drop_prob:
            return None
        pre_depth, cur_depth = depth
        if single_image_mode or cur_depth is None:
            depth_input = pre_depth
        else:
            depth_input = torch.cat([pre_depth, cur_depth], dim=0)
        if self.training:
            depth_input = self._corrupt_depth(depth_input)
        feature_shapes = [feat.shape for feat in projected_outs]
        residuals = self.depth_adapter(depth_input, feature_shapes)
        if residuals is None:
            return None
        return [residual.to(dtype=feat.dtype, device=feat.device) for residual, feat in zip(residuals, projected_outs)]

    def _corrupt_depth(self, depth_input):
        probs = [
            ("zero", self.depth_zero_prob),
            ("random", self.depth_random_prob),
            ("shuffle", self.depth_shuffle_prob),
        ]
        total_prob = sum(max(prob, 0.0) for _, prob in probs)
        if total_prob <= 0:
            return depth_input
        sample = torch.rand((1,), device=depth_input.device)[0]
        if sample >= total_prob:
            return depth_input
        cursor = depth_input.new_tensor(0.0)
        for mode, prob in probs:
            if prob <= 0:
                continue
            cursor = cursor + prob
            if sample < cursor:
                if mode == "zero":
                    return depth_input.new_zeros(depth_input.shape)
                if mode == "random":
                    return torch.rand_like(depth_input)
                if mode == "shuffle":
                    flat = depth_input.flatten(1)
                    idx = torch.randperm(flat.shape[1], device=depth_input.device)
                    return flat[:, idx].view_as(depth_input)
        return depth_input
