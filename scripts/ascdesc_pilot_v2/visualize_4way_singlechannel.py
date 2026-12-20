#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Four-way comparison for 37V specifically, same style as the 3-way slides
(temporal context + predictions + ground truth, magma colormap, no error
maps): OLDEST (real ~7.05K STAIR-Tr) / OLD (dual, 26ch) / NEW (channel-as-
token, 26ch) / NEWEST (single-channel 37V-only, 2ch) -- to see the
single-channel result visually against ground truth and against every
other model tried so far, not just its own RMSE number.

6 examples: 2 land, 2 ocean, 2 coast, all at 37V (the only channel the
single-channel model has).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")
DIAG_ROOT = Path("/lustre/home/mariyam/diagnostics/asc_desc_test")
MIXED_GRID_ROOT = DIAG_ROOT / "grids" / "mixed"

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
CMAP_NAME = "magma"
OFFSETS = [0, -2, -1, 1, 2]
DONOR_OFFSETS = [-1, 1]
CHNAME = "37V"
CH = ALL_CHANNELS.index(CHNAME)

DISPLAY_SLOT_IDX = [1, 2, 0, 3, 4]
DISPLAY_SLOT_LABELS = ["t-2", "t-1", "target (masked)", "t+1", "t+2"]

EXAMPLES_PLAN = [
    ("land", 0), ("land", 1),
    ("ocean", 0), ("ocean", 1),
    ("coast", 0), ("coast", 1),
]


def unscale(v, lo, hi):
    return (v + 1.0) / 2.0 * (hi - lo) + lo


def unscale_zscore(v, mean, std):
    return v * std + mean


def load_oldest(path):
    model = STAIRTr(in_channels=13, out_channels=13, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                     enc_channels=8, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6,
                     temporal_mode="learned", patch_mode="nonoverlap", use_global=False, use_skip_decoder=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    y_lo = np.array(ckpt["y_lo"]).reshape(13)
    y_hi = np.array(ckpt["y_hi"]).reshape(13)
    return model, y_lo, y_hi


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


def load_singlechannel(path):
    model = STAIRTr(in_channels=2, out_channels=2, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                     enc_channels=8, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6,
                     temporal_mode="learned", patch_mode="nonoverlap", use_global=False, use_skip_decoder=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    print(f"loaded single-channel checkpoint: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K channel={ckpt['channel']}")
    return model


def masked_rmse(pred_k, gt_k, mask):
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(((pred_k[mask] - gt_k[mask]) ** 2).mean()))


def mixed_day_path(day):
    return MIXED_GRID_ROOT / f"{day.year}" / f"GMI_mixedTest_{day:%Y%m%d}.nc"


def load_mixed_13ch(day):
    ds = xr.open_dataset(mixed_day_path(day))
    s1 = ds["S1_Tc"].sel(channel_S1=S1_CHANNELS).values.astype(np.float32)
    s2 = ds["S2_Tc"].sel(channel_S2=S2_CHANNELS).values.astype(np.float32)
    ds.close()
    return np.concatenate([s1, s2], axis=0)


def build_oldest_input(target_day_str, r, c, scored_hidden_region, x_mean, x_std, donor_rng):
    target_day = pd.Timestamp(target_day_str)
    sl = (slice(None), slice(r, r + PATCH_SIZE), slice(c, c + PATCH_SIZE))

    donor_offset = int(donor_rng.choice(DONOR_OFFSETS))
    donor_day = target_day + pd.Timedelta(days=donor_offset)
    mixed_donor = load_mixed_13ch(donor_day)
    donor_gap = ~np.any(np.isfinite(mixed_donor), axis=0)[sl[1], sl[2]]

    mixed_t = load_mixed_13ch(target_day)[sl]
    nat_valid_t = np.any(np.isfinite(mixed_t), axis=0)
    hidden_target = (~nat_valid_t) | donor_gap | scored_hidden_region

    target_z = np.nan_to_num((mixed_t - x_mean.reshape(13, 1, 1)) / x_std.reshape(13, 1, 1), nan=0.0)
    target_z[:, hidden_target] = 0.0

    slots = [target_z]
    for off in OFFSETS[1:]:
        d = target_day + pd.Timedelta(days=off)
        g = load_mixed_13ch(d)[sl]
        gz = np.nan_to_num((g - x_mean.reshape(13, 1, 1)) / x_std.reshape(13, 1, 1), nan=0.0)
        slots.append(gz.astype(np.float32))

    x = np.concatenate(slots, axis=0).astype(np.float32)
    return x


def slot_channel_indices(ch_idx):
    idxs = []
    for slot in range(N_TEMPORAL):
        idxs.append(slot * 26 + ch_idx)
        idxs.append(slot * 26 + 13 + ch_idx)
    return idxs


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

    rng = np.random.default_rng(7)
    chosen = []
    for label, _ in EXAMPLES_PLAN:
        pass
    seen = {}
    for label, _ in EXAMPLES_PLAN:
        n_seen = seen.get(label, 0)
        pick = rng.choice(pools[label], size=n_seen + 1, replace=False)[-1]
        seen[label] = n_seen + 1
        chosen.append((int(pick), label, float(land_fracs[pick]), day_A[pick].decode(),
                        int(row0[pick]), int(col0[pick])))
    return chosen


def main():
    norm_stats_pilot = json.loads((ROOT / "data" / "norm_stats_pilot.json").read_text())
    p1 = np.array(norm_stats_pilot["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats_pilot["y_p99"], dtype=np.float32)
    x_mean_pilot = np.array(norm_stats_pilot["x_mean"], dtype=np.float32)
    x_std_pilot = np.array(norm_stats_pilot["x_std"], dtype=np.float32)

    norm_stats_c1b = json.loads(Path("/lustre/home/mariyam/GMI_1C-R/inpainting_fixed/norm_stats_config1b.json").read_text())
    x_mean13 = np.array(norm_stats_c1b["x_mean"], dtype=np.float32)
    x_std13 = np.array(norm_stats_c1b["x_std"], dtype=np.float32)

    model_oldest, y_lo, y_hi = load_oldest(ROOT.parents[2] / "GMI_project" / "checkpoints_stairtr" / "best_stairtr.pt")
    model_dual = load_dual(ROOT / "checkpoints_ascdesc_dual" / "best_stairtr_dual.pt")
    model_chan = load_chantoken(ROOT / "checkpoints_ascdesc_chantoken" / "best_stairtr_chantoken.pt")
    model_single = load_singlechannel(ROOT / "checkpoints_ascdesc_dual_37V" / "best_stairtr_dual_singlechannel.pt")

    idxs = slot_channel_indices(CH)
    chosen = pick_patch_indices()
    cmap = plt.get_cmap(CMAP_NAME).copy(); cmap.set_bad(color="#c8c8c8")
    donor_rng = np.random.default_rng(42)

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:

        for idx, label, lf, day, r, c in chosen:
            x = f["X_gmi"][idx]; y = f["Y"][idx]
            loss_mask = fm["loss_mask"][idx].astype(bool)
            gap_mask = fm["gap_mask_input"][idx]
            x_slots = x.reshape(N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)

            x_t = torch.from_numpy(x).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred_dual = model_dual(x_t).numpy()[0]
                pred_chan = model_chan(x_t).numpy()[0]

            x_single = x[idxs].reshape(10, PATCH_SIZE, PATCH_SIZE)
            x_single_t = torch.from_numpy(x_single).view(1, N_TEMPORAL, 2, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred_single = model_single(x_single_t).numpy()[0]

            gt_asc_k = unscale(y[CH], p1[CH], p99[CH])
            gt_desc_k = unscale(y[13 + CH], p1[CH], p99[CH])
            nat_valid_asc = gap_mask[0, 0].astype(bool)
            nat_valid_desc = gap_mask[0, 1].astype(bool)
            loss_asc, loss_desc = loss_mask[0], loss_mask[1]
            scored_region = loss_asc | loss_desc

            x_oldest = build_oldest_input(day, r, c, scored_region, x_mean13, x_std13, donor_rng)
            x_oldest_t = torch.from_numpy(x_oldest).view(1, N_TEMPORAL, 13, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred_oldest = model_oldest(x_oldest_t).numpy()[0]
            pred_oldest_k = unscale(pred_oldest[CH], y_lo[CH], y_hi[CH])

            vmin = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 2)
            vmax = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 98)

            fig, axes = plt.subplots(2, 10, figsize=(33, 7.2))
            rmse_summary = {}

            for row_i, (pass_name, gt_k, nat_valid, loss_pass, half_off, single_off) in enumerate([
                ("ASC", gt_asc_k, nat_valid_asc, loss_asc, 0, 0),
                ("DESC", gt_desc_k, nat_valid_desc, loss_desc, 13, 1),
            ]):
                for col_i, disk_si in enumerate(DISPLAY_SLOT_IDX):
                    sl_z = x_slots[disk_si, half_off + CH]
                    hidden = (sl_z == 0.0)
                    sl_k = unscale_zscore(sl_z, x_mean_pilot[CH], x_std_pilot[CH])
                    ax = axes[row_i, col_i]
                    ax.imshow(np.where(hidden, np.nan, sl_k), cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                    if row_i == 0:
                        ax.set_title(DISPLAY_SLOT_LABELS[col_i], fontsize=10)
                    ax.set_xticks([]); ax.set_yticks([])
                    if col_i == 0:
                        ax.set_ylabel(pass_name, fontsize=12, fontweight="bold")

                pred_dual_k = unscale(pred_dual[half_off + CH], p1[CH], p99[CH])
                pred_chan_k = unscale(pred_chan[half_off + CH], p1[CH], p99[CH])
                pred_single_k = unscale(pred_single[single_off], p1[CH], p99[CH])
                rmse_oldest = masked_rmse(pred_oldest_k, gt_k, loss_pass)
                rmse_dual = masked_rmse(pred_dual_k, gt_k, loss_pass)
                rmse_chan = masked_rmse(pred_chan_k, gt_k, loss_pass)
                rmse_single = masked_rmse(pred_single_k, gt_k, loss_pass)
                rmse_summary[pass_name] = (rmse_oldest, rmse_dual, rmse_chan, rmse_single)

                preds = [("OLDEST (real ~7.05K)", pred_oldest_k, rmse_oldest),
                         ("OLD (dual, 26ch)", pred_dual_k, rmse_dual),
                         ("NEW (chan-as-token, 26ch)", pred_chan_k, rmse_chan),
                         ("NEWEST (37V-only, 2ch)", pred_single_k, rmse_single)]
                for pi, (name, arr, rmse) in enumerate(preds):
                    ax = axes[row_i, 5 + pi]
                    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                    ax.set_title(f"{name}\nRMSE={rmse:.2f}K" if row_i == 0 else f"RMSE={rmse:.2f}K", fontsize=9.5)
                    ax.set_xticks([]); ax.set_yticks([])

                gt_display = np.where(nat_valid, gt_k, np.nan)
                ax = axes[row_i, 9]
                ax.imshow(gt_display, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.contour(loss_pass.astype(float), levels=[0.5], colors="#2ec4ff", linewidths=1.1)
                ax.set_title("Ground truth\n(blue = scored)" if row_i == 0 else "", fontsize=9.5)
                ax.set_xticks([]); ax.set_yticks([])

            cbar_ax = fig.add_axes([0.925, 0.15, 0.011, 0.65])
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), cax=cbar_ax, label="K")

            fig.suptitle(
                f"{label.upper()} | {CHNAME} | {day} | land_frac={lf:.2f} | "
                f"ASC: {rmse_summary['ASC'][0]:.1f}→{rmse_summary['ASC'][1]:.1f}→{rmse_summary['ASC'][2]:.1f}→{rmse_summary['ASC'][3]:.1f}K   "
                f"DESC: {rmse_summary['DESC'][0]:.1f}→{rmse_summary['DESC'][1]:.1f}→{rmse_summary['DESC'][2]:.1f}→{rmse_summary['DESC'][3]:.1f}K  (oldest→old→new→newest)",
                fontsize=12,
            )
            fig.tight_layout(rect=[0, 0, 0.92, 0.92])
            out = FIG_DIR / f"4way_{label}_{CHNAME}_idx{idx}.png"
            fig.savefig(out, dpi=110)
            plt.close(fig)
            print(f"saved {out}  ASC {rmse_summary['ASC']}  DESC {rmse_summary['DESC']}")


if __name__ == "__main__":
    main()
