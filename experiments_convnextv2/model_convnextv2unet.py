#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ConvNeXtV2-UNet: same macro U-Net topology as gmi.model.UNet (4 encoder
levels + bottleneck, same filter widths, same skip-connection pattern),
with each plain ConvBlock replaced by a ConvNeXtV2 block (depthwise 7x7
conv, LayerNorm, inverted-bottleneck MLP, GELU, GRN -- Woo et al. 2023).
Downsampling uses a strided 2x2 conv instead of MaxPool2d (closer to the
ConvNeXtV2 paper), but keeps the exact same spatial schedule (160->80->40->
20->10) so this is an isolated architecture-block comparison against the
existing UNet baseline, not a confounded change to the overall topology.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GRN(nn.Module):
    """Global Response Normalization (ConvNeXtV2, Woo et al. 2023, Eq. 3-5).
    Operates on channels-last tensors [B,H,W,C]."""
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, mlp_ratio * dim)
        self.act = nn.GELU()
        self.grn = GRN(mlp_ratio * dim)
        self.pwconv2 = nn.Linear(mlp_ratio * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)       # NCHW -> NHWC
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)       # NHWC -> NCHW
        return inp + x


class ConvNeXtV2Stage(nn.Module):
    """1x1 projection to the stage width, then n_blocks ConvNeXtV2 blocks --
    the drop-in replacement for gmi.model.ConvBlock."""
    def __init__(self, in_ch: int, out_ch: int, n_blocks: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.blocks = nn.Sequential(*[ConvNeXtV2Block(out_ch) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return self.blocks(x)


class ConvNeXtV2UpStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, n_blocks: int = 2):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.stage = ConvNeXtV2Stage(out_ch + skip_ch, out_ch, n_blocks=n_blocks)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.stage(x)


class ConvNeXtV2UNet(nn.Module):
    """Same encoder/decoder depth and filter widths as gmi.model.UNet
    (8,16,32,64, bottleneck 128) for a controlled comparison."""
    def __init__(self, in_channels: int = 69, out_channels: int = 13,
                 base_filters: tuple = (8, 16, 32, 64), n_blocks_per_stage: int = 2,
                 final_activation: str = "identity"):
        super().__init__()
        f1, f2, f3, f4 = base_filters
        bottleneck_ch = f4 * 2

        self.enc1 = ConvNeXtV2Stage(in_channels, f1, n_blocks_per_stage)
        self.down1 = nn.Conv2d(f1, f1, kernel_size=2, stride=2)

        self.enc2 = ConvNeXtV2Stage(f1, f2, n_blocks_per_stage)
        self.down2 = nn.Conv2d(f2, f2, kernel_size=2, stride=2)

        self.enc3 = ConvNeXtV2Stage(f2, f3, n_blocks_per_stage)
        self.down3 = nn.Conv2d(f3, f3, kernel_size=2, stride=2)

        self.enc4 = ConvNeXtV2Stage(f3, f4, n_blocks_per_stage)
        self.down4 = nn.Conv2d(f4, f4, kernel_size=2, stride=2)

        self.bottleneck = ConvNeXtV2Stage(f4, bottleneck_ch, n_blocks_per_stage)

        self.dec4 = ConvNeXtV2UpStage(bottleneck_ch, f4, f4, n_blocks_per_stage)
        self.dec3 = ConvNeXtV2UpStage(f4, f3, f3, n_blocks_per_stage)
        self.dec2 = ConvNeXtV2UpStage(f3, f2, f2, n_blocks_per_stage)
        self.dec1 = ConvNeXtV2UpStage(f2, f1, f1, n_blocks_per_stage)

        self.out_conv = nn.Conv2d(f1, out_channels, kernel_size=1)
        if final_activation == "identity":
            self.final_activation = nn.Identity()
        elif final_activation == "tanh":
            self.final_activation = nn.Tanh()
        else:
            raise ValueError("final_activation must be identity or tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        x = self.down1(s1)

        s2 = self.enc2(x)
        x = self.down2(s2)

        s3 = self.enc3(x)
        x = self.down3(s3)

        s4 = self.enc4(x)
        x = self.down4(s4)

        x = self.bottleneck(x)

        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        x = self.out_conv(x)
        return self.final_activation(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = ConvNeXtV2UNet(in_channels=69, out_channels=13)
    x = torch.randn(2, 69, 160, 160)
    y = m(x)
    print("output shape:", y.shape)
    print("params:", count_parameters(m))
