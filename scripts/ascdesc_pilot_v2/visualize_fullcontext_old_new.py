#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One detailed example combining the full temporal-context gallery style
(visualize_dual_gallery.py: t-2..t+2 context, like slides 9/10) with the
old-vs-new model comparison: context(5) + OLD pred + NEW pred + ground
truth + scored-region-only, two rows (ASC/DESC).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_chantoken import STAIRTrChanToken

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_dual"
FIG_DIR = ROOT / "figures"

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
DISPLAY_SLOT_IDX = [1, 2, 0, 3, 4]
DISPLAY_SLOT_LABELS = ["t-2", "t-1", "target (masked)", "t+1", "t+2"]

IDX = 220          # land, 10V -- same example as slide 9 / compare_land_10V
CHNAME = "10V"


def unscale_percentile(v, p1, p99):
    return (v + 1.0) / 2.0 * (p99 - p1) + p1


def unscale_zscore(v, mean, std):
    return v * std + mean


def load_dual(path):
    model = STAIRTr(in_channels=26, out_channels=26, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                     enc_channels=8, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6,
                     temporal_mode="learned", patch_mode="nonoverlap", use_global=False, use_skip_decoder=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    return model


def load_chantoken(path):
    model = STAIRTrChanToken(n_channels=26, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                              enc_mid=32, enc_channels=4, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    return model


def masked_rmse(pred_k, gt_k, mask):
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(((pred_k[mask] - gt_k[mask]) ** 2).mean()))


def main():
    norm_stats = json.loads((ROOT / "data" / "norm_stats_pilot.json").read_text())
    x_mean = np.array(norm_stats["x_mean"], dtype=np.float32)
    x_std = np.array(norm_stats["x_std"], dtype=np.float32)
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)
    ch = ALL_CHANNELS.index(CHNAME)

    model_dual = load_dual(ROOT / "checkpoints_ascdesc_dual" / "best_stairtr_dual.pt")
    model_chan = load_chantoken(ROOT / "checkpoints_ascdesc_chantoken" / "best_stairtr_chantoken.pt")

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:
        x = f["X_gmi"][IDX]
        y = f["Y"][IDX]
        day = f["day_A"][IDX].decode()
        loss_mask = fm["loss_mask"][IDX].astype(bool)
        gap_mask = fm["gap_mask_input"][IDX]

    x_t = torch.from_numpy(x).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
    with torch.no_grad():
        pred_dual = model_dual(x_t).numpy()[0]
        pred_chan = model_chan(x_t).numpy()[0]

    x_slots = x.reshape(N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
    gt_asc_k = unscale_percentile(y[ch], p1[ch], p99[ch])
    gt_desc_k = unscale_percentile(y[13 + ch], p1[ch], p99[ch])
    nat_valid_asc = gap_mask[0, 0].astype(bool)
    nat_valid_desc = gap_mask[0, 1].astype(bool)
    loss_asc, loss_desc = loss_mask[0], loss_mask[1]

    vmin = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 2)
    vmax = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 98)
    cmap = plt.get_cmap("magma").copy(); cmap.set_bad(color="#c8c8c8")

    fig, axes = plt.subplots(2, 9, figsize=(30, 7.2))

    for row_i, (pass_name, gt_k, nat_valid, loss_pass, half_off) in enumerate([
        ("ASC", gt_asc_k, nat_valid_asc, loss_asc, 0),
        ("DESC", gt_desc_k, nat_valid_desc, loss_desc, 13),
    ]):
        for col_i, disk_si in enumerate(DISPLAY_SLOT_IDX):
            sl_z = x_slots[disk_si, half_off + ch]
            hidden = (sl_z == 0.0)
            sl_k = unscale_zscore(sl_z, x_mean[ch], x_std[ch])
            ax = axes[row_i, col_i]
            ax.imshow(np.where(hidden, np.nan, sl_k), cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
            if row_i == 0:
                ax.set_title(DISPLAY_SLOT_LABELS[col_i], fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(pass_name, fontsize=12, fontweight="bold")

        pred_dual_k = unscale_percentile(pred_dual[half_off + ch], p1[ch], p99[ch])
        pred_chan_k = unscale_percentile(pred_chan[half_off + ch], p1[ch], p99[ch])
        rmse_dual = masked_rmse(pred_dual_k, gt_k, loss_pass)
        rmse_chan = masked_rmse(pred_chan_k, gt_k, loss_pass)

        ax = axes[row_i, 5]
        ax.imshow(pred_dual_k, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(f"OLD prediction\nRMSE={rmse_dual:.2f}K" if row_i == 0 else f"RMSE={rmse_dual:.2f}K", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[row_i, 6]
        ax.imshow(pred_chan_k, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(f"NEW prediction\nRMSE={rmse_chan:.2f}K" if row_i == 0 else f"RMSE={rmse_chan:.2f}K", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        gt_display = np.where(nat_valid, gt_k, np.nan)
        ax = axes[row_i, 7]
        ax.imshow(gt_display, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.contour(loss_pass.astype(float), levels=[0.5], colors="#ff3b3b", linewidths=1.2)
        ax.set_title("Ground truth\n(red = scored)" if row_i == 0 else "", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        isolated = np.where(loss_pass, gt_k, np.nan)
        ax = axes[row_i, 8]
        ax.imshow(isolated, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(f"Scored region\nn={int(loss_pass.sum())}px" if row_i == 0 else f"n={int(loss_pass.sum())}px", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    cbar_ax = fig.add_axes([0.925, 0.15, 0.012, 0.65])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), cax=cbar_ax, label="K")

    fig.suptitle(f"LAND | {CHNAME} | {day} | full temporal context, OLD vs NEW prediction, ground truth, scored region",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 0.92, 0.93])
    out = FIG_DIR / f"fullcontext_oldnew_{CHNAME}_idx{IDX}.png"
    fig.savefig(out, dpi=115)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
