#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qualitative old-vs-new comparison gallery: plain dual STAIR-Tr (8.638K) vs.
channel-as-token STAIR-Tr (7.719K), same validation patches (same seed as
visualize_dual_gallery.py, so these are the identical land/ocean/coast
examples shown in the earlier artifact -- directly comparable).

Per example: ground truth, OLD prediction, NEW prediction, OLD |error|,
NEW |error| -- two rows (ASC / DESC). Each example is explicitly tagged
land/ocean/coast so surface-type performance is visible at a glance, not
just per-channel.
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
import xarray as xr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_chantoken import STAIRTrChanToken

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_dual"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")

EXAMPLES_PLAN = [
    ("land", "10V"),
    ("land", "89H"),
    ("ocean", "37H"),
    ("ocean", "166V"),
    ("coast", "183pm3V"),
]


def unscale_percentile(v, p1, p99):
    return (v + 1.0) / 2.0 * (p99 - p1) + p1


def load_dual(path: Path) -> STAIRTr:
    model = STAIRTr(in_channels=26, out_channels=26, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                     enc_channels=8, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6,
                     temporal_mode="learned", patch_mode="nonoverlap", use_global=False, use_skip_decoder=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    return model


def load_chantoken(path: Path) -> STAIRTrChanToken:
    model = STAIRTrChanToken(n_channels=26, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                              enc_mid=32, enc_channels=4, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    return model


def pick_patch_indices():
    frland_ds = xr.open_dataset(FRLAND_FILE)
    frland = frland_ds["FRLAND"].values
    frland_ds.close()

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:
        row0 = f["row0"][:]; col0 = f["col0"][:]; day_A = f["day_A"][:]
        loss_mask = fm["loss_mask"]
        n = row0.shape[0]
        land_fracs = np.zeros(n); checkable_fracs = np.zeros(n)
        for i in range(n):
            r, c = row0[i], col0[i]
            land_fracs[i] = frland[r:r + PATCH_SIZE, c:c + PATCH_SIZE].mean()
            m = loss_mask[i]
            checkable_fracs[i] = (m[0] | m[1]).mean()

    good = checkable_fracs > 0.05
    land_idx = np.where(good & (land_fracs > 0.8))[0]
    ocean_idx = np.where(good & (land_fracs < 0.1))[0]
    coast_idx = np.where(good & (land_fracs > 0.3) & (land_fracs < 0.7))[0]
    pools = {"land": land_idx, "ocean": ocean_idx, "coast": coast_idx}

    rng = np.random.default_rng(11)
    chosen = []
    seen_per_label = {}
    for label, chname in EXAMPLES_PLAN:
        pool = pools[label]
        n_seen = seen_per_label.get(label, 0)
        pick = rng.choice(pool, size=n_seen + 1, replace=False)[-1]
        seen_per_label[label] = n_seen + 1
        chosen.append((int(pick), label, chname, float(land_fracs[pick]),
                        float(checkable_fracs[pick]), day_A[pick].decode(),
                        int(row0[pick]), int(col0[pick])))
    return chosen


def masked_rmse(pred_k, gt_k, mask):
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(((pred_k[mask] - gt_k[mask]) ** 2).mean()))


def main():
    norm_stats = json.loads((ROOT / "data" / "norm_stats_pilot.json").read_text())
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)

    model_dual = load_dual(ROOT / "checkpoints_ascdesc_dual" / "best_stairtr_dual.pt")
    model_chan = load_chantoken(ROOT / "checkpoints_ascdesc_chantoken" / "best_stairtr_chantoken.pt")

    chosen = pick_patch_indices()

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:

        for idx, label, chname, lf, cf, day, r, c in chosen:
            ch = ALL_CHANNELS.index(chname)
            x = f["X_gmi"][idx]
            y = f["Y"][idx]
            loss_mask = fm["loss_mask"][idx].astype(bool)
            gap_mask = fm["gap_mask_input"][idx]

            x_t = torch.from_numpy(x).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred_dual = model_dual(x_t).numpy()[0]
                pred_chan = model_chan(x_t).numpy()[0]

            gt_asc_k = unscale_percentile(y[ch], p1[ch], p99[ch])
            gt_desc_k = unscale_percentile(y[13 + ch], p1[ch], p99[ch])
            nat_valid_asc = gap_mask[0, 0].astype(bool)
            nat_valid_desc = gap_mask[0, 1].astype(bool)
            loss_asc, loss_desc = loss_mask[0], loss_mask[1]

            vmin = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 2)
            vmax = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 98)
            cmap = plt.get_cmap("viridis").copy(); cmap.set_bad(color="#c8c8c8")
            err_cmap = plt.get_cmap("magma").copy(); err_cmap.set_bad(color="#e8e8e8")

            fig, axes = plt.subplots(2, 5, figsize=(18, 7.2))
            rmse_summary = {}

            for row_i, (pass_name, gt_k, nat_valid, loss_pass, half_off) in enumerate([
                ("ASC", gt_asc_k, nat_valid_asc, loss_asc, 0),
                ("DESC", gt_desc_k, nat_valid_desc, loss_desc, 13),
            ]):
                pred_dual_k = unscale_percentile(pred_dual[half_off + ch], p1[ch], p99[ch])
                pred_chan_k = unscale_percentile(pred_chan[half_off + ch], p1[ch], p99[ch])
                rmse_dual = masked_rmse(pred_dual_k, gt_k, loss_pass)
                rmse_chan = masked_rmse(pred_chan_k, gt_k, loss_pass)
                rmse_summary[pass_name] = (rmse_dual, rmse_chan)

                gt_display = np.where(nat_valid, gt_k, np.nan)
                ax = axes[row_i, 0]
                ax.imshow(gt_display, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.contour(loss_pass.astype(float), levels=[0.5], colors="#ff3b3b", linewidths=1.0)
                ax.set_title("Ground truth" if row_i == 0 else "", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_ylabel(pass_name, fontsize=12, fontweight="bold")

                ax = axes[row_i, 1]
                ax.imshow(pred_dual_k, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.set_title(f"OLD (plain dual)\nRMSE={rmse_dual:.2f}K" if row_i == 0 else f"RMSE={rmse_dual:.2f}K", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

                ax = axes[row_i, 2]
                ax.imshow(pred_chan_k, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.set_title(f"NEW (channel-as-token)\nRMSE={rmse_chan:.2f}K" if row_i == 0 else f"RMSE={rmse_chan:.2f}K", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

                err_max = np.nanpercentile(np.where(loss_pass, np.abs(pred_dual_k - gt_k), np.nan), 95)
                err_max = max(err_max, 1.0)

                err_dual = np.where(loss_pass, np.abs(pred_dual_k - gt_k), np.nan)
                ax = axes[row_i, 3]
                im_e = ax.imshow(err_dual, cmap=err_cmap, vmin=0, vmax=err_max, origin="upper")
                ax.set_title("OLD |error|\n(scored region)" if row_i == 0 else "", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

                err_chan = np.where(loss_pass, np.abs(pred_chan_k - gt_k), np.nan)
                ax = axes[row_i, 4]
                ax.imshow(err_chan, cmap=err_cmap, vmin=0, vmax=err_max, origin="upper")
                ax.set_title("NEW |error|\n(scored region)" if row_i == 0 else "", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

            cbar_ax = fig.add_axes([0.925, 0.55, 0.012, 0.35])
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), cax=cbar_ax, label="K")
            cbar_ax2 = fig.add_axes([0.925, 0.12, 0.012, 0.35])
            fig.colorbar(im_e, cax=cbar_ax2, label="|error| K")

            fig.suptitle(
                f"SURFACE: {label.upper()}  |  channel={chname}  |  {day}  land_frac={lf:.2f}  |  "
                f"ASC: {rmse_summary['ASC'][0]:.2f}K -> {rmse_summary['ASC'][1]:.2f}K   "
                f"DESC: {rmse_summary['DESC'][0]:.2f}K -> {rmse_summary['DESC'][1]:.2f}K  (old -> new)",
                fontsize=12,
            )
            fig.tight_layout(rect=[0, 0, 0.92, 0.92])
            out = FIG_DIR / f"compare_{label}_{chname}_idx{idx}.png"
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print(f"saved {out}  ASC old={rmse_summary['ASC'][0]:.3f} new={rmse_summary['ASC'][1]:.3f}  "
                  f"DESC old={rmse_summary['DESC'][0]:.3f} new={rmse_summary['DESC'][1]:.3f}")


if __name__ == "__main__":
    main()
