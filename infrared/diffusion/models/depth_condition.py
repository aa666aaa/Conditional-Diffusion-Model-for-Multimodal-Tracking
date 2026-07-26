import torch
import torch.nn.functional as F
from torch import nn

from yolox.models.network_blocks import BaseConv


class ZeroConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


class DepthConditionAdapter(nn.Module):
    def __init__(self, hidden_dim, act="silu"):
        super().__init__()
        mid_dim = max(32, hidden_dim // 4)
        self.stem = nn.Sequential(
            BaseConv(1, mid_dim, ksize=3, stride=2, act=act),
            BaseConv(mid_dim, mid_dim, ksize=3, stride=2, act=act),
            BaseConv(mid_dim, hidden_dim, ksize=3, stride=2, act=act),
        )
        self.refine = nn.ModuleList(
            [
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=1, act=act),
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=1, act=act),
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=1, act=act),
            ]
        )
        self.zero_convs = nn.ModuleList([ZeroConv2d(hidden_dim, hidden_dim) for _ in range(3)])

    def forward(self, depth, feature_shapes):
        if depth is None:
            return None
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        depth = depth.to(dtype=self.stem[0].conv.weight.dtype)
        base = self.stem(depth)
        residuals = []
        for refine, zero_conv, shape in zip(self.refine, self.zero_convs, feature_shapes):
            _, _, h, w = shape
            level = F.interpolate(base, size=(h, w), mode="bilinear", align_corners=False)
            residuals.append(zero_conv(refine(level)))
        return residuals


class MultiScaleDepthConditionAdapter(nn.Module):
    def __init__(self, hidden_dim, act="silu"):
        super().__init__()
        mid_dim = max(32, hidden_dim // 4)
        self.stem = nn.Sequential(
            BaseConv(1, mid_dim, ksize=3, stride=2, act=act),
            BaseConv(mid_dim, mid_dim, ksize=3, stride=2, act=act),
            BaseConv(mid_dim, hidden_dim, ksize=3, stride=2, act=act),
        )
        self.downsamples = nn.ModuleList(
            [
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=2, act=act),
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=2, act=act),
            ]
        )
        self.refine = nn.ModuleList(
            [
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=1, act=act),
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=1, act=act),
                BaseConv(hidden_dim, hidden_dim, ksize=3, stride=1, act=act),
            ]
        )
        self.zero_convs = nn.ModuleList([ZeroConv2d(hidden_dim, hidden_dim) for _ in range(3)])

    def forward(self, depth, feature_shapes):
        if depth is None:
            return None
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        depth = depth.to(dtype=self.stem[0].conv.weight.dtype)
        p3 = self.stem(depth)
        p4 = self.downsamples[0](p3)
        p5 = self.downsamples[1](p4)
        pyramid = [p3, p4, p5]
        residuals = []
        for level, refine, zero_conv, shape in zip(pyramid, self.refine, self.zero_convs, feature_shapes):
            _, _, h, w = shape
            if level.shape[-2:] != (h, w):
                level = F.interpolate(level, size=(h, w), mode="bilinear", align_corners=False)
            residuals.append(zero_conv(refine(level)))
        return residuals
