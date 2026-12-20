#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Channel-as-token extension of STAIRTr: adds a THIRD decoupled self-attention
axis (channel) alongside the existing temporal and spatial axes, so the
model has an explicit mechanism to learn relationships between channels
(e.g. 89H-ascending vs 89H-descending, or 37V vs 89V) through attention
weights, instead of only through early conv mixing.

Why this is needed (measured, not assumed): in the plain dual-output
STAIRTr, all 26 input channels are merged by a conv encoder BEFORE any
attention happens, and attention only ever runs over the temporal (5-slot)
and spatial (16x16-patch) axes. check_ascdesc_separation.py showed that
model collapses the real ascending/descending contrast down to 14-58% of
its true magnitude depending on channel, with near-zero correlation to the
true contrast pattern on the S1 (10-89 GHz) channels in particular -- this
model is the direct response to that finding.

Design, mirroring STAIRTrBlock's existing pattern exactly (each attention
stage merges the OTHER axes into the batch dimension, a trick already used
for L in the original code -- here just extended to also cover C):

  input x: [B, L, C, H, W]   L=5 temporal slots, C=26 channels (13 asc+13desc)

  1) PerChannelConvEncoder: a SHARED small conv net (not one encoder per
     channel -- that would be 26x the parameters) applied independently to
     every (slot, channel) plane: [B*L*C, 1, H, W] -> [B*L*C, enc_ch, H, W]
  2) patch_embed (shared, like v1): -> tokens [B, L, C, N, D]
  3) + temporal_embed [1,L,1,1,D] + channel_embed [1,1,C,1,D] (NEW, one
     learned identity vector per physical channel) + pos_embed [1,1,1,N,D]
  4) n_blocks x ChanTokenBlock: temporal self-attn (across L) -> channel
     self-attn (across C, NEW) -> spatial self-attn (across N), each
     residual+LN+FFN, fully decoupled so cost stays O(L^2)+O(C^2)+O(N^2)
     per block rather than the combinatorial O((L*C*N)^2) a single joint
     attention over all tokens would cost.
  5) target slot (index 0) tokens -> patch_unembed (shared) -> PerChannel
     ConvDecoder (shared) -> [B, C, H, W] -> Tanh
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PerChannelConvNet(nn.Module):
    """Shared (not per-channel-weighted) small conv stack, applied with the
    channel axis folded into the batch dimension -- keeps parameter count
    independent of C, unlike running a real multi-channel conv over all 26
    channels at once (which is what collapses channel identity in v1)."""
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 1),
        )

    def forward(self, x):
        return self.net(x)


class ChanTokenBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int):
        super().__init__()
        self.ln_t1 = nn.LayerNorm(d_model)
        self.temporal_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_t2 = nn.LayerNorm(d_model)
        self.ffn_t = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))

        self.ln_c1 = nn.LayerNorm(d_model)
        self.channel_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_c2 = nn.LayerNorm(d_model)
        self.ffn_c = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))

        self.ln_s1 = nn.LayerNorm(d_model)
        self.spatial_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_s2 = nn.LayerNorm(d_model)
        self.ffn_s = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))

    def forward(self, x):
        # x: [B, L, C, N, D]
        B, L, C, N, D = x.shape

        # --- temporal self-attention: across L, grouped by (C, N) ---
        xt = x.permute(0, 2, 3, 1, 4).reshape(B * C * N, L, D)
        h = self.ln_t1(xt)
        a, _ = self.temporal_attn(h, h, h)
        xt = xt + a
        xt = xt + self.ffn_t(self.ln_t2(xt))
        x = xt.reshape(B, C, N, L, D).permute(0, 3, 1, 2, 4)  # -> [B,L,C,N,D]

        # --- channel self-attention: across C, grouped by (L, N) -- NEW ---
        xc = x.permute(0, 1, 3, 2, 4).reshape(B * L * N, C, D)
        h = self.ln_c1(xc)
        a, _ = self.channel_attn(h, h, h)
        xc = xc + a
        xc = xc + self.ffn_c(self.ln_c2(xc))
        x = xc.reshape(B, L, N, C, D).permute(0, 1, 3, 2, 4)  # -> [B,L,C,N,D]

        # --- spatial self-attention: across N, grouped by (L, C) ---
        xs = x.reshape(B * L * C, N, D)
        h = self.ln_s1(xs)
        a, _ = self.spatial_attn(h, h, h)
        xs = xs + a
        xs = xs + self.ffn_s(self.ln_s2(xs))
        x = xs.reshape(B, L, C, N, D)

        return x


class STAIRTrChanToken(nn.Module):
    def __init__(self, n_channels: int = 26, n_temporal: int = 5,
                 patch_size: int = 16, img_size: int = 160,
                 enc_mid: int = 32, enc_channels: int = 4,
                 d_model: int = 128, n_heads: int = 8, ffn_dim: int = 512, n_blocks: int = 6):
        super().__init__()
        self.n_channels = n_channels
        self.n_temporal = n_temporal
        self.patch_size = patch_size
        self.n_patches_side = img_size // patch_size
        self.n_patches = self.n_patches_side ** 2

        self.encoder = PerChannelConvNet(1, enc_mid, enc_channels)
        self.patch_embed = nn.Conv2d(enc_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.patch_unembed = nn.ConvTranspose2d(d_model, enc_channels, kernel_size=patch_size, stride=patch_size)
        self.decoder = PerChannelConvNet(enc_channels, enc_mid, 1)

        self.temporal_embed = nn.Parameter(torch.zeros(1, n_temporal, 1, 1, d_model))
        nn.init.trunc_normal_(self.temporal_embed, std=0.02)
        self.channel_embed = nn.Parameter(torch.zeros(1, 1, n_channels, 1, d_model))
        nn.init.trunc_normal_(self.channel_embed, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, 1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([ChanTokenBlock(d_model, n_heads, ffn_dim) for _ in range(n_blocks)])
        self.out_act = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C, H, W] -- L index 0 is the target day (masked/dummy-filled)
        B, L, C, H, W = x.shape
        assert C == self.n_channels, f"expected {self.n_channels} channels, got {C}"

        planes = x.reshape(B * L * C, 1, H, W)
        feat = self.encoder(planes)                      # [B*L*C, enc_ch, H, W]
        tok = self.patch_embed(feat)                      # [B*L*C, D, H/p, W/p]
        D = tok.shape[1]
        tok = tok.flatten(2).transpose(1, 2)               # [B*L*C, N, D]
        tok = tok.reshape(B, L, C, self.n_patches, D)

        tok = tok + self.temporal_embed + self.channel_embed + self.pos_embed

        for blk in self.blocks:
            tok = blk(tok)

        target_tok = tok[:, 0]                              # [B, C, N, D]
        target_tok = target_tok.reshape(B * C, self.n_patches, D).transpose(1, 2)
        target_tok = target_tok.reshape(B * C, D, self.n_patches_side, self.n_patches_side)

        feat_out = self.patch_unembed(target_tok)           # [B*C, enc_ch, H, W]
        out = self.decoder(feat_out)                         # [B*C, 1, H, W]
        out = out.reshape(B, C, H, W)
        return self.out_act(out)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = STAIRTrChanToken()
    x = torch.randn(2, 5, 26, 160, 160)
    y = m(x)
    print("output shape:", y.shape)
    print("params:", count_parameters(m))
