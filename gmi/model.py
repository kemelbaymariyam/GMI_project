#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper-inspired U-Net for GMI gap-filling / reconstruction.

Flexible channels:
- in_channels = 78  -> GMI only
- in_channels = 80  -> GMI + FRLAND + FRLANDICE
- out_channels = 13 -> target GMI channels
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UNetConfig:
    in_channels: int = 80
    out_channels: int = 13
    base_filters: tuple[int, int, int, int] = (8, 16, 32, 64)
    use_batchnorm: bool = False
    final_activation: str = "identity"  # identity | sigmoid | tanh


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_batchnorm: bool = False) -> None:
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_batchnorm)]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not use_batchnorm))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_batchnorm: bool = False) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch, use_batchnorm=use_batchnorm)

    @staticmethod
    def _match_size(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        _, _, rh, rw = ref.shape

        dh = rh - h
        dw = rw - w

        if dh > 0 or dw > 0:
            pad_left = max(dw // 2, 0)
            pad_right = max(dw - pad_left, 0)
            pad_top = max(dh // 2, 0)
            pad_bottom = max(dh - pad_top, 0)
            x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))

        _, _, h, w = x.shape
        if h > rh:
            top = (h - rh) // 2
            x = x[:, :, top:top + rh, :]
        if w > rw:
            left = (w - rw) // 2
            x = x[:, :, :, left:left + rw]
        return x

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self._match_size(x, skip)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    Paper-inspired U-Net:
      encoder filters: 8, 16, 32, 64
      bottleneck: 128
      decoder: 64, 32, 16, 8
    """
    def __init__(
        self,
        in_channels: int = 80,
        out_channels: int = 13,
        base_filters: tuple[int, int, int, int] = (8, 16, 32, 64),
        use_batchnorm: bool = False,
        final_activation: str = "identity",
    ) -> None:
        super().__init__()
        if len(base_filters) != 4:
            raise ValueError("base_filters must have length 4")

        f1, f2, f3, f4 = base_filters
        bottleneck_ch = f4 * 2

        self.enc1 = ConvBlock(in_channels, f1, use_batchnorm)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(f1, f2, use_batchnorm)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(f2, f3, use_batchnorm)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(f3, f4, use_batchnorm)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(f4, bottleneck_ch, use_batchnorm)

        self.dec4 = UpBlock(bottleneck_ch, f4, f4, use_batchnorm)
        self.dec3 = UpBlock(f4, f3, f3, use_batchnorm)
        self.dec2 = UpBlock(f3, f2, f2, use_batchnorm)
        self.dec1 = UpBlock(f2, f1, f1, use_batchnorm)

        self.out_conv = nn.Conv2d(f1, out_channels, kernel_size=1)

        if final_activation == "identity":
            self.final_activation = nn.Identity()
        elif final_activation == "sigmoid":
            self.final_activation = nn.Sigmoid()
        elif final_activation == "tanh":
            self.final_activation = nn.Tanh()
        else:
            raise ValueError("final_activation must be identity, sigmoid, or tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        x = self.pool1(s1)

        s2 = self.enc2(x)
        x = self.pool2(s2)

        s3 = self.enc3(x)
        x = self.pool3(s3)

        s4 = self.enc4(x)
        x = self.pool4(s4)

        x = self.bottleneck(x)

        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        x = self.out_conv(x)
        return self.final_activation(x)


class UNetPaper(nn.Module):
    """
    Architecture-faithful reproduction of Jang et al. (2024, Fig. 5): 3 encoder
    levels (8, 16, 32 filters) each followed by 2x2 max-pooling, then a FOURTH
    conv stage (64 filters) that IS the bottleneck itself -- no further pooling,
    no channel-doubling -- with Dropout(0.5) applied there, matching the paper's
    diagram exactly. Decoder mirrors back up through 3 skip connections (from
    the 3 pooled levels only; the 64-ch stage has no skip, since it's the
    bottleneck, not a 4th skipped level).

    This differs from this project's existing `UNet` class, which adds an
    extra (4th) pooling after the 64-filter level plus a separate, wider
    (128-channel) bottleneck stage not described in the paper -- verified by
    directly reading Fig. 5 and Section 3.3 of the source paper. That
    extra stage roughly doubles the receptive field (140px vs. this class's
    ~68px, both computed layer-by-layer), which plausibly made this project's
    own patch-size/receptive-field mismatch worse than the paper's own design
    would have had.
    """

    def __init__(
        self,
        in_channels: int = 80,
        out_channels: int = 13,
        base_filters: tuple[int, int, int, int] = (8, 16, 32, 64),
        use_batchnorm: bool = False,
        final_activation: str = "identity",
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if len(base_filters) != 4:
            raise ValueError("base_filters must have length 4 (3 pooled levels + 1 bottleneck level)")

        f1, f2, f3, f4 = base_filters

        self.enc1 = ConvBlock(in_channels, f1, use_batchnorm)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(f1, f2, use_batchnorm)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(f2, f3, use_batchnorm)
        self.pool3 = nn.MaxPool2d(2)

        # This IS the bottleneck (paper's "4th spatial level") -- no pooling
        # after it, no channel-doubling, just dropout as in Fig. 5.
        self.bottleneck = ConvBlock(f3, f4, use_batchnorm)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.dec3 = UpBlock(f4, f3, f3, use_batchnorm)
        self.dec2 = UpBlock(f3, f2, f2, use_batchnorm)
        self.dec1 = UpBlock(f2, f1, f1, use_batchnorm)

        self.out_conv = nn.Conv2d(f1, out_channels, kernel_size=1)

        if final_activation == "identity":
            self.final_activation = nn.Identity()
        elif final_activation == "sigmoid":
            self.final_activation = nn.Sigmoid()
        elif final_activation == "tanh":
            self.final_activation = nn.Tanh()
        else:
            raise ValueError("final_activation must be identity, sigmoid, or tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        x = self.pool1(s1)

        s2 = self.enc2(x)
        x = self.pool2(s2)

        s3 = self.enc3(x)
        x = self.pool3(s3)

        x = self.bottleneck(x)
        x = self.dropout(x)

        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        x = self.out_conv(x)
        return self.final_activation(x)


class PartialConv2d(nn.Module):
    """Partial convolution (Liu et al., ECCV 2018). Unlike a plain Conv2d fed a
    concatenated mask channel, the mask here is propagated and renormalized at
    *every* layer: each output pixel's convolution is rescaled by how much of
    its receptive field was actually real (vs. filled/hole), and the mask
    itself is updated (a pixel becomes "valid" for the next layer as soon as
    at least one real pixel fell under the kernel). Takes and returns a
    single-channel mask shared across all feature channels, matching the
    original paper's formulation.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1,
                 padding: int = 1, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=bias)
        self.register_buffer("mask_kernel", torch.ones(1, 1, kernel_size, kernel_size))
        self.slide_winsize = float(kernel_size * kernel_size)
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            update_mask = F.conv2d(mask, self.mask_kernel, stride=self.stride, padding=self.padding)
            mask_ratio = self.slide_winsize / (update_mask + 1e-8)
            update_mask = torch.clamp(update_mask, 0, 1)
            mask_ratio = mask_ratio * update_mask

        raw_out = self.conv(x * mask)
        if self.conv.bias is not None:
            bias = self.conv.bias.view(1, -1, 1, 1)
            out = (raw_out - bias) * mask_ratio + bias
            out = out * update_mask
        else:
            out = raw_out * mask_ratio
        return out, update_mask


class PartialConvBlock(nn.Module):
    """Two partial convolutions + ReLU, the partial-conv analog of ConvBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pconv1 = PartialConv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pconv2 = PartialConv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.pconv1(x, mask)
        x = self.relu1(x)
        x, mask = self.pconv2(x, mask)
        x = self.relu2(x)
        return x, mask


class PartialUpBlock(nn.Module):
    """Upsample + concat skip (data and mask both), then a PartialConvBlock."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = PartialConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                skip_x: torch.Tensor, skip_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.up(x)
        mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
        x = torch.cat([skip_x, x], dim=1)
        mask = torch.max(torch.cat([skip_mask, mask], dim=1), dim=1, keepdim=True).values
        return self.conv(x, mask)


class PartialConvUNet(nn.Module):
    """Same topology as UNet (4 encoder/decoder levels, base_filters, 2x bottleneck
    width) but built from PartialConv2d instead of Conv2d, so the mask is
    correctly renormalized and propagated through every layer rather than only
    given once at the input. Takes the input mask as a separate argument
    (single channel, 1=observed/0=hole) rather than concatenated to x.
    """

    def __init__(
        self,
        in_channels: int = 13,
        out_channels: int = 13,
        base_filters: tuple[int, int, int, int] = (8, 16, 32, 64),
    ) -> None:
        super().__init__()
        if len(base_filters) != 4:
            raise ValueError("base_filters must have length 4")
        f1, f2, f3, f4 = base_filters
        bottleneck_ch = f4 * 2

        self.enc1 = PartialConvBlock(in_channels, f1)
        self.enc2 = PartialConvBlock(f1, f2)
        self.enc3 = PartialConvBlock(f2, f3)
        self.enc4 = PartialConvBlock(f3, f4)
        self.bottleneck = PartialConvBlock(f4, bottleneck_ch)

        self.dec4 = PartialUpBlock(bottleneck_ch, f4, f4)
        self.dec3 = PartialUpBlock(f4, f3, f3)
        self.dec2 = PartialUpBlock(f3, f2, f2)
        self.dec1 = PartialUpBlock(f2, f1, f1)

        self.out_conv = nn.Conv2d(f1, out_channels, kernel_size=1)

    @staticmethod
    def _pool(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.max_pool2d(x, 2)
        mask = F.max_pool2d(mask, 2)  # a 2x2 block is "valid" if any pixel in it was
        return x, mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s1, m1 = self.enc1(x, mask)
        x, m = self._pool(s1, m1)

        s2, m2 = self.enc2(x, m)
        x, m = self._pool(s2, m2)

        s3, m3 = self.enc3(x, m)
        x, m = self._pool(s3, m3)

        s4, m4 = self.enc4(x, m)
        x, m = self._pool(s4, m4)

        x, m = self.bottleneck(x, m)

        x, m = self.dec4(x, m, s4, m4)
        x, m = self.dec3(x, m, s3, m3)
        x, m = self.dec2(x, m, s2, m2)
        x, m = self.dec1(x, m, s1, m1)

        return self.out_conv(x)


class PICLModel(nn.Module):
    """Physical Indicators-guided CNN-LSTM (Wang et al. 2025, IEEE TGRS).
    Per-pixel time-series gap-filling: 5 days of [BT, PR, SD, SM, t_d] -> next-day BT.
    Input: [B, 5, 5] (time, feature). Output: [B] (sigmoid-bounded, scale to real BT outside the model).
    """
    def __init__(self, n_features: int = 5, cnn_filters: int = 64, lstm_units: int = 64,
                 n_lstm_layers: int = 3, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(n_features, cnn_filters, kernel_size, stride=1, padding=pad)
        self.conv2 = nn.Conv1d(cnn_filters, cnn_filters, kernel_size, stride=1, padding=pad)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=cnn_filters, hidden_size=lstm_units,
                             num_layers=n_lstm_layers, batch_first=True)
        self.fc = nn.Linear(lstm_units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, T=5, F=5] -> conv over time axis expects [B, F, T]
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.transpose(1, 2)  # [B, T, cnn_filters] for LSTM
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # final time step's hidden state
        y = self.sigmoid(self.fc(last)).squeeze(-1)
        return y


class STAIRTrConvEncoder(nn.Module):
    """4x (3x3 conv + BN + ReLU) then 1x1 conv, channels in_ch -> ... -> out_ch.
    Keeps spatial resolution; reduces channel depth only (Zhao et al. 2026, Sec II.D.1)."""
    def __init__(self, in_channels: int, mid_channels: int = 128, out_channels: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 1),
        )

    def forward(self, x):
        return self.net(x)


class STAIRTrBlock(nn.Module):
    """One decoupled spatio-temporal transformer block: temporal MSA (across the L
    temporal instances, same spatial token) then spatial MSA (across all spatial
    tokens, same temporal instance), each with residual + LN + FFN (Zhao et al. 2026,
    Sec II.D.2).

    use_global=True adds two more sub-layers after the spatial MSA, mirroring
    Earthformer's actual Eq. 7/8 (Gao et al. 2022, verified directly against the
    paper text) rather than a read-only simplification: local spatial tokens
    (query) attend to the global vectors (Eq. 7 analogue), AND the global vectors
    themselves are updated by attending back to this crop's own target-day local
    tokens (Eq. 8 analogue) -- genuine bidirectional exchange, refined at every
    block, not computed once and left static. The one structural difference from
    the paper: Earthformer's G and X are the SAME input at different attention
    granularities (G aggregates the one sample it's already processing); here,
    "global" (whole 1440x2880 map) and "local" (160px crop) are genuinely
    different inputs, so G is INITIALIZED from a cheap offline whole-day summary
    (GlobalEncoder) instead of a learned CLS-style parameter -- that's the one
    place this departs from the paper, and it's a deliberate cost trade-off: a
    real per-sample full-map forward pass would be computationally infeasible
    here, this way still gives G genuine, true whole-globe content to start from
    before the bidirectional refinement takes over."""
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, use_global: bool = False):
        super().__init__()
        self.use_global = use_global
        self.ln_t1 = nn.LayerNorm(d_model)
        self.temporal_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_t2 = nn.LayerNorm(d_model)
        self.ffn_t = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))

        self.ln_s1 = nn.LayerNorm(d_model)
        self.spatial_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_s2 = nn.LayerNorm(d_model)
        self.ffn_s = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model))

        if use_global:
            self.ln_g_read = nn.LayerNorm(d_model)        # Eq.7: local queries global
            self.global_read_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.ln_g_write = nn.LayerNorm(d_model)        # Eq.8: global queries local (target slot)
            self.global_write_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

    def forward(self, x, global_tok=None):
        # x: [B, L, N, D]  (batch, temporal instances, spatial tokens, dim)
        # global_tok: [B, G, D] or None -- same global vectors read by every L slot,
        # but updated using only the target slot (index 0)'s local tokens.
        B, L, N, D = x.shape

        # temporal self-attention: attend across L, independently per spatial token
        xt = x.permute(0, 2, 1, 3).reshape(B * N, L, D)   # [B*N, L, D]
        h = self.ln_t1(xt)
        a, _ = self.temporal_attn(h, h, h)
        xt = xt + a
        xt = xt + self.ffn_t(self.ln_t2(xt))
        x = xt.reshape(B, N, L, D).permute(0, 2, 1, 3)    # back to [B, L, N, D]

        # spatial self-attention: attend across N, independently per temporal instance
        xs = x.reshape(B * L, N, D)                        # [B*L, N, D]
        h = self.ln_s1(xs)
        a, _ = self.spatial_attn(h, h, h)
        xs = xs + a

        if self.use_global and global_tok is not None:
            # Eq.7 analogue: local tokens (every L slot) read from the global vectors.
            g_kv = global_tok.repeat_interleave(L, dim=0)   # [B,G,D] -> [B*L,G,D]
            h_g = self.ln_g_read(xs)
            a_g, _ = self.global_read_attn(h_g, g_kv, g_kv)
            xs = xs + a_g

            # Eq.8 analogue: global vectors are updated by attending back to this
            # crop's own target-day local tokens (L index 0) -- genuine write-back,
            # not a fixed/static summary reused unchanged across all 6 blocks.
            xs_per_L = xs.reshape(B, L, N, D)
            x_target_local = xs_per_L[:, 0]                 # [B, N, D]
            h_gw = self.ln_g_write(global_tok)
            kv_write = torch.cat([h_gw, x_target_local], dim=1)  # [B, G+N, D]
            g_delta, _ = self.global_write_attn(h_gw, kv_write, kv_write)
            global_tok = global_tok + g_delta

        xs = xs + self.ffn_s(self.ln_s2(xs))
        x = xs.reshape(B, L, N, D)
        return x, global_tok


class GlobalEncoder(nn.Module):
    """Turns a cheap, coarse (5deg, 36x72) masked-average-pooled whole-globe summary
    of the target day's own REAL observed swath data (precomputed once per day,
    offline -- see build_global_summary_cache.py) into a small fixed set of G
    learned global vectors, the Earthformer-style context every local spatial-token
    cross-attention step can read from. Input channels = 13 BT + 1 valid-fraction
    (so the model can tell an empty 5deg cell from a genuinely cold/odd one)."""
    def __init__(self, d_model: int = 128, n_global: int = 32, in_channels: int = 14):
        super().__init__()
        self.n_global = n_global
        # Factor n_global into a (h,w) pool grid matching the coarse cache's 36:72
        # (1:2) aspect ratio, so the global cache ACTUALLY determines token count
        # (previously hardcoded to (4,8), silently ignoring this argument).
        h = max(1, round((n_global / 2) ** 0.5))
        while n_global % h != 0:
            h -= 1
        w = n_global // h
        self.pool_hw = (h, w)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 36x72 -> 18x36
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),            # 18x36 -> 9x18
            nn.Conv2d(128, d_model, 3, padding=1), nn.ReLU(inplace=True),                 # 9x18, project to d_model
        )
        self.pool = nn.AdaptiveAvgPool2d(self.pool_hw)  # -> G = h*w == n_global, exactly

    def forward(self, coarse_bt, coarse_validfrac):
        # coarse_bt: [B,13,36,72], coarse_validfrac: [B,36,72]
        x = torch.cat([coarse_bt, coarse_validfrac.unsqueeze(1)], dim=1)  # [B,14,36,72]
        feat = self.net(x)                 # [B, d_model, 9, 18]
        feat = self.pool(feat)             # [B, d_model, h, w], h*w == n_global
        B, D = feat.shape[0], feat.shape[1]
        return feat.flatten(2).transpose(1, 2)  # [B, G=32, D]


class STAIRTr(nn.Module):
    """Adapted from Zhao et al. 2026 (STAIR-Tr): conv encoder -> decoupled
    spatio-temporal transformer -> conv decoder, for gap-filling a target day
    using L-1 real reference days from other dates (here: t-2,t-1,t+1,t+2).

    Adaptations from the paper, done deliberately (not oversights):
    - joint multi-channel model (in_channels/out_channels = 13) instead of one
      model per spectral band, for consistency with our other configs.
    - L=5 temporal instances (1 target + 4 real references), not padded to 7,
      since we have exactly 4 real neighboring days, not 6.
    - Tanh output, so the target is scaled to roughly [-1,1] (percentile-based),
      mirroring PICL's sigmoid/[0,1] scaling choice for the same reason.
    """
    def __init__(self, in_channels: int = 13, out_channels: int = 13, n_temporal: int = 5,
                 patch_size: int = 16, img_size: int = 160, enc_channels: int = 8,
                 d_model: int = 128, n_heads: int = 8, ffn_dim: int = 512, n_blocks: int = 6,
                 temporal_mode: str = "learned", patch_mode: str = "nonoverlap", overlap_pad: int = 4,
                 use_global: bool = False, n_global: int = 32, use_skip_decoder: bool = False):
        super().__init__()
        self.use_global = use_global
        self.use_skip_decoder = use_skip_decoder
        if temporal_mode not in ("learned", "calendar"):
            raise ValueError("temporal_mode must be 'learned' or 'calendar'")
        if patch_mode not in ("nonoverlap", "overlap"):
            raise ValueError("patch_mode must be 'nonoverlap' or 'overlap'")
        self.n_temporal = n_temporal
        self.patch_size = patch_size
        self.n_patches_side = img_size // patch_size
        self.n_patches = self.n_patches_side ** 2
        self.temporal_mode = temporal_mode
        self.patch_mode = patch_mode

        self.encoder = STAIRTrConvEncoder(in_channels, out_channels=enc_channels)
        if patch_mode == "nonoverlap":
            # v1 behavior: non-overlapping 16x16 blocks, zero weight-sharing across
            # the block boundary -- proven (by an equivalence-to-linear-layer check)
            # to be the root cause of the measured 16px blockiness artifact.
            self.patch_embed = nn.Conv2d(enc_channels, d_model, kernel_size=patch_size, stride=patch_size)
            self.patch_unembed = nn.ConvTranspose2d(d_model, enc_channels, kernel_size=patch_size, stride=patch_size)
        else:
            # v2a: overlapping patch embed/unembed -- kernel wider than stride so
            # adjacent tokens' receptive fields (embed) and output contributions
            # (unembed) genuinely overlap, directly breaking the zero-weight-sharing
            # property. Padding chosen so the token grid size is unchanged (still
            # n_patches_side x n_patches_side): kernel = patch_size + 2*overlap_pad,
            # stride = patch_size, padding = overlap_pad.
            k = patch_size + 2 * overlap_pad
            self.patch_embed = nn.Conv2d(enc_channels, d_model, kernel_size=k, stride=patch_size, padding=overlap_pad)
            self.patch_unembed = nn.ConvTranspose2d(d_model, enc_channels, kernel_size=k, stride=patch_size, padding=overlap_pad)
            # ConvTranspose2d SUMS overlapping contributions -- normalize by how many
            # tokens contribute to each output pixel (the classic "fold" normalization).
            # Computed once via a throwaway unit-weight ConvTranspose2d on an
            # all-ones token grid, cached as a buffer (not a parameter, not trained).
            with torch.no_grad():
                dummy = nn.ConvTranspose2d(1, 1, kernel_size=k, stride=patch_size, padding=overlap_pad, bias=False)
                dummy.weight.fill_(1.0)
                ones_in = torch.ones(1, 1, self.n_patches_side, self.n_patches_side)
                overlap_count = dummy(ones_in)  # [1,1,H,W], each entry = how many tokens cover that output pixel
            self.register_buffer("unembed_norm", overlap_count.clamp(min=1.0))

        if temporal_mode == "learned":
            # v1 behavior: learned, indexed only by sequence slot, no connection
            # to the real calendar date -- kept for exact backward compatibility
            # with the v1 checkpoint.
            self.temporal_embed = nn.Parameter(torch.zeros(1, n_temporal, 1, d_model))
            nn.init.trunc_normal_(self.temporal_embed, std=0.02)
        # temporal_mode == "calendar": no learned parameter -- the real
        # T_t = day_of_year/366 scalar (Zhao et al. 2026, Eq. 4) is supplied per
        # forward() call via t_doy and broadcast-added directly, exactly as the
        # paper's equation specifies (a scalar shift, not a learned per-dim vector).

        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([STAIRTrBlock(d_model, n_heads, ffn_dim, use_global=use_global) for _ in range(n_blocks)])
        if use_global:
            self.global_encoder = GlobalEncoder(d_model=d_model, n_global=n_global)
        # use_skip_decoder: Earthformer's decoder cross-attends back to the matching
        # encoder level's own hidden state at every resolution stage (its CuboidCross
        # layers, verified directly from the paper's Table 9) -- STAIR-Tr's single-stage
        # decoder has no equivalent at all, it only ever sees the patch-unembedded
        # tokens. This is the closest isolated adaptation of that idea to STAIR-Tr's flat
        # (non-hierarchical) architecture: concatenate the TARGET day's own raw
        # encoder feature map (full 160x160 resolution, computed before patchify, so it
        # was never bottlenecked through the non-overlapping tokenization that causes
        # the 16px blockiness) directly into the decoder, alongside the patch-unembedded
        # tokens -- a skip connection carrying the same information the local path
        # already has, just via a path that isn't forced through the lossy per-token
        # reconstruction. Everything else (patchify, attention, temporal embedding)
        # stays identical to v1.
        decoder_in_ch = enc_channels * 2 if use_skip_decoder else enc_channels
        self.decoder = nn.Sequential(
            nn.Conv2d(decoder_in_ch, enc_channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(enc_channels, out_channels, 3, padding=1),
        )
        self.out_act = nn.Tanh()

    def forward(self, x, t_doy=None, coarse_bt=None, coarse_validfrac=None):
        # x: [B, L, C, H, W] -- L=n_temporal, index 0 = target day (masked/dummy-filled)
        # t_doy: [B, L] real day-of-year/366 per sample per temporal slot -- required
        # when temporal_mode == "calendar", ignored otherwise.
        # coarse_bt/coarse_validfrac: [B,13,36,72]/[B,36,72] -- required when
        # use_global=True (see GlobalEncoder / build_global_summary_cache.py).
        B, L, C, H, W = x.shape
        feat = self.encoder(x.reshape(B * L, C, H, W))              # [B*L, enc_ch, H, W]
        tok = self.patch_embed(feat)                                 # [B*L, D, H/p, W/p]
        D = tok.shape[1]
        tok = tok.flatten(2).transpose(1, 2).reshape(B, L, self.n_patches, D)  # [B,L,N,D]

        if self.temporal_mode == "learned":
            tok = tok + self.temporal_embed + self.pos_embed
        else:
            if t_doy is None:
                raise ValueError("temporal_mode='calendar' requires t_doy at forward()")
            tok = tok + t_doy.to(tok.dtype).view(B, L, 1, 1) + self.pos_embed

        global_tok = None
        if self.use_global:
            if coarse_bt is None or coarse_validfrac is None:
                raise ValueError("use_global=True requires coarse_bt and coarse_validfrac at forward()")
            global_tok = self.global_encoder(coarse_bt, coarse_validfrac)  # [B, G, D], computed once, fixed across blocks

        for blk in self.blocks:
            tok, global_tok = blk(tok, global_tok=global_tok)

        target_tok = tok[:, 0]                                       # [B, N, D] -- the target day's tokens
        target_tok = target_tok.transpose(1, 2).reshape(B, D, self.n_patches_side, self.n_patches_side)
        feat_out = self.patch_unembed(target_tok)                    # [B, enc_ch, H, W]
        if self.patch_mode == "overlap":
            feat_out = feat_out / self.unembed_norm

        if self.use_skip_decoder:
            enc_ch = feat.shape[1]
            feat_by_slot = feat.reshape(B, L, enc_ch, H, W)
            target_feat = feat_by_slot[:, 0]                         # [B, enc_ch, H, W] -- same encoder, pre-patchify
            feat_out = torch.cat([feat_out, target_feat], dim=1)     # [B, 2*enc_ch, H, W]

        out = self.decoder(feat_out)
        return self.out_act(out)


class ConvBlock3D(nn.Module):
    """Two 3x3x3 Conv3d + ReLU, operating jointly over (time, height, width) at a
    fixed temporal length -- the 3D analog of ConvBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TemporalCollapse(nn.Module):
    """Collapses the explicit T axis to 1 via a single Conv3d whose kernel spans
    the *entire* temporal extent (kernel_size=(n_temporal,1,1), no padding) --
    a genuine learned temporal mixing, not a pick/average/reshape -- then squeezes
    to a plain 2D [B,C,H,W] tensor for the (shared, 2D) decoder."""

    def __init__(self, ch: int, n_temporal: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, kernel_size=(n_temporal, 1, 1), padding=0)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))   # [B,ch,1,H,W]
        return x.squeeze(2)           # [B,ch,H,W]


class Conv3DUNet(nn.Module):
    """Ordinary (mask-NOT-renormalized, mask-as-input-channel) 3D UNet: genuine
    joint convolution over (time, height, width) through a 4-level encoder with
    only-spatial pooling (kernel=(1,2,2), T stays fixed at n_temporal throughout
    the encoder and bottleneck), then each level's features (bottleneck + 4 skips)
    are collapsed from T->1 via TemporalCollapse before reusing the SAME 2D
    decoder (UpBlock) as the plain 2D UNet -- so Conv3D and Config 2 share an
    identical decoder, isolating the encoder's temporal handling as the one
    changed factor.

    Input: [B, in_channels, n_temporal, H, W] -- in_channels = 13 data + 1 mask
    channel per day (mask concatenated, NOT partial-conv renormalized -- that is
    PartialConv3DUNet's job). Output: [B, out_channels, H, W], the single target
    day's prediction.
    """

    def __init__(
        self,
        in_channels: int = 14,
        out_channels: int = 13,
        base_filters: tuple[int, int, int, int] = (8, 16, 32, 64),
        n_temporal: int = 5,
    ) -> None:
        super().__init__()
        if len(base_filters) != 4:
            raise ValueError("base_filters must have length 4")
        f1, f2, f3, f4 = base_filters
        bottleneck_ch = f4 * 2

        self.enc1 = ConvBlock3D(in_channels, f1)
        self.enc2 = ConvBlock3D(f1, f2)
        self.enc3 = ConvBlock3D(f2, f3)
        self.enc4 = ConvBlock3D(f3, f4)
        self.bottleneck3d = ConvBlock3D(f4, bottleneck_ch)
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2))

        self.collapse1 = TemporalCollapse(f1, n_temporal)
        self.collapse2 = TemporalCollapse(f2, n_temporal)
        self.collapse3 = TemporalCollapse(f3, n_temporal)
        self.collapse4 = TemporalCollapse(f4, n_temporal)
        self.collapse_bottleneck = TemporalCollapse(bottleneck_ch, n_temporal)

        self.dec4 = UpBlock(bottleneck_ch, f4, f4)
        self.dec3 = UpBlock(f4, f3, f3)
        self.dec2 = UpBlock(f3, f2, f2)
        self.dec1 = UpBlock(f2, f1, f1)
        self.out_conv = nn.Conv2d(f1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x); x = self.pool(s1)
        s2 = self.enc2(x); x = self.pool(s2)
        s3 = self.enc3(x); x = self.pool(s3)
        s4 = self.enc4(x); x = self.pool(s4)
        x = self.bottleneck3d(x)

        x = self.collapse_bottleneck(x)
        s1c, s2c, s3c, s4c = self.collapse1(s1), self.collapse2(s2), self.collapse3(s3), self.collapse4(s4)

        x = self.dec4(x, s4c)
        x = self.dec3(x, s3c)
        x = self.dec2(x, s2c)
        x = self.dec1(x, s1c)
        return self.out_conv(x)


class PartialConv3d(nn.Module):
    """Partial convolution (Liu et al., ECCV 2018), promoted to 3D: the 3D analog
    of PartialConv2d, operating over (time, height, width) jointly. The mask is a
    single channel shared across feature channels, propagated and renormalized at
    every layer exactly as in the 2D version, just with a (kT,kH,kW) kernel."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, padding=padding, bias=bias)
        self.register_buffer("mask_kernel", torch.ones(1, 1, kernel_size, kernel_size, kernel_size))
        self.slide_winsize = float(kernel_size ** 3)
        self.padding = padding

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            update_mask = F.conv3d(mask, self.mask_kernel, padding=self.padding)
            mask_ratio = self.slide_winsize / (update_mask + 1e-8)
            update_mask = torch.clamp(update_mask, 0, 1)
            mask_ratio = mask_ratio * update_mask

        raw_out = self.conv(x * mask)
        if self.conv.bias is not None:
            bias = self.conv.bias.view(1, -1, 1, 1, 1)
            out = (raw_out - bias) * mask_ratio + bias
            out = out * update_mask
        else:
            out = raw_out * mask_ratio
        return out, update_mask


class PartialConv3DBlock(nn.Module):
    """Two PartialConv3d + ReLU, the 3D analog of PartialConvBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pconv1 = PartialConv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pconv2 = PartialConv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.pconv1(x, mask)
        x = self.relu1(x)
        x, mask = self.pconv2(x, mask)
        x = self.relu2(x)
        return x, mask


class PartialConv3DUNet(nn.Module):
    """Mask-aware spatiotemporal UNet: same topology and same width schedule as
    Conv3DUNet (fair, isolated comparison -- only the encoder's handling of
    missing data differs), built from PartialConv3d instead of Conv3d, so the
    validity mask is renormalized and propagated through every encoder layer
    rather than only given once as an input channel. Pooling (data and mask)
    is spatial-only (kernel=(1,2,2)), matching Conv3DUNet exactly.

    Documented, intentional departures from a "pure" Appel/STpconv replication:
    - the paper's mask formulation is adapted to this project's single-shared-
      mask-per-day convention (one mask channel per time step, matching Config 2
      and the rest of this project), not a per-channel mask;
    - the T->1 temporal collapse before the (shared, 2D) decoder is an ordinary
      Conv3d + ReLU (not a further partial-conv step), applied to
      mask-renormalized features that have already been multiplied by their own
      propagated mask -- a deliberate simplification so Conv3D and PartialConv3D
      share the identical decoder and collapse topology, isolating "mask-aware
      encoder vs. not" as the one changed factor; it is not claimed to be a
      faithful reproduction of the paper's own decoder.

    Input: data [B, 13, n_temporal, H, W] (NOT pre-masked -- PartialConv3d masks
    it internally via x*mask at each layer) and mask [B, 1, n_temporal, H, W]
    (1=observed, 0=hole), supplied SEPARATELY (not concatenated), matching
    PartialConvUNet's convention. Output: [B, out_channels, H, W].
    """

    def __init__(
        self,
        in_channels: int = 13,
        out_channels: int = 13,
        base_filters: tuple[int, int, int, int] = (8, 16, 32, 64),
        n_temporal: int = 5,
    ) -> None:
        super().__init__()
        if len(base_filters) != 4:
            raise ValueError("base_filters must have length 4")
        f1, f2, f3, f4 = base_filters
        bottleneck_ch = f4 * 2

        self.enc1 = PartialConv3DBlock(in_channels, f1)
        self.enc2 = PartialConv3DBlock(f1, f2)
        self.enc3 = PartialConv3DBlock(f2, f3)
        self.enc4 = PartialConv3DBlock(f3, f4)
        self.bottleneck3d = PartialConv3DBlock(f4, bottleneck_ch)

        self.collapse1 = TemporalCollapse(f1, n_temporal)
        self.collapse2 = TemporalCollapse(f2, n_temporal)
        self.collapse3 = TemporalCollapse(f3, n_temporal)
        self.collapse4 = TemporalCollapse(f4, n_temporal)
        self.collapse_bottleneck = TemporalCollapse(bottleneck_ch, n_temporal)

        self.dec4 = UpBlock(bottleneck_ch, f4, f4)
        self.dec3 = UpBlock(f4, f3, f3)
        self.dec2 = UpBlock(f3, f2, f2)
        self.dec1 = UpBlock(f2, f1, f1)
        self.out_conv = nn.Conv2d(f1, out_channels, kernel_size=1)

    @staticmethod
    def _pool(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.max_pool3d(x, kernel_size=(1, 2, 2))
        mask = F.max_pool3d(mask, kernel_size=(1, 2, 2))   # a block is "valid" if any element in it was
        return x, mask

    def _collapse(self, feat: torch.Tensor, mask: torch.Tensor, collapse: "TemporalCollapse") -> torch.Tensor:
        feat = feat * mask   # zero out anything the propagated mask still calls invalid before mixing T
        return collapse(feat)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s1, m1 = self.enc1(x, mask)
        x, m = self._pool(s1, m1)
        s2, m2 = self.enc2(x, m)
        x, m = self._pool(s2, m2)
        s3, m3 = self.enc3(x, m)
        x, m = self._pool(s3, m3)
        s4, m4 = self.enc4(x, m)
        x, m = self._pool(s4, m4)
        x, m = self.bottleneck3d(x, m)

        x = self._collapse(x, m, self.collapse_bottleneck)
        s1c = self._collapse(s1, m1, self.collapse1)
        s2c = self._collapse(s2, m2, self.collapse2)
        s3c = self._collapse(s3, m3, self.collapse3)
        s4c = self._collapse(s4, m4, self.collapse4)

        x = self.dec4(x, s4c)
        x = self.dec3(x, s3c)
        x = self.dec2(x, s2c)
        x = self.dec1(x, s1c)
        return self.out_conv(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cfg = UNetConfig(in_channels=80, out_channels=13)
    model = UNet(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        base_filters=cfg.base_filters,
        use_batchnorm=cfg.use_batchnorm,
        final_activation=cfg.final_activation,
    )
    x = torch.randn(2, cfg.in_channels, 40, 40)
    y = model(x)
    print("Input shape :", tuple(x.shape))
    print("Output shape:", tuple(y.shape))
    print("Trainable params:", count_parameters(model))
