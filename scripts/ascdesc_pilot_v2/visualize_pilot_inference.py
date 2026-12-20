#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Input / ground-truth / prediction crops for the STAIRTr pilot (mixed vs
ascdesc), across a few diverse patches (land-heavy, ocean, coast) and a few
representative channels (low-freq V, high-freq H, an S2 window and an S2
sounding channel).

For each (patch, channel):
  Input (gappy target-day slot, mixed grid, real Kelvin)
  Ground truth (Y, real Kelvin)
  Mixed-model prediction
  AscDesc-model prediction
  |error| maps for both models (same color scale, for fair comparison)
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

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

SHOW_CHANNELS = ["10V", "89H", "166V", "183pm3V"]  # low-freq V, high-freq H, S2 window, S2 sounding

FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")
PATCH_SIZE = 160
N_TEMPORAL = 5
TARGET_SLOT = 0  # index 0 = target day (fully dummy-filled in X_gmi, per the fixed data builder)


def unscale_percentile(v, p1, p99):
    return (v + 1.0) / 2.0 * (p99 - p1) + p1


def unscale_zscore(v, mean, std):
    return v * std + mean


def load_checkpoint(path: Path, in_channels: int) -> STAIRTr:
    model = STAIRTr(
        in_channels=in_channels, out_channels=13, n_temporal=N_TEMPORAL,
        patch_size=16, img_size=160, enc_channels=8, d_model=128, n_heads=8,
        ffn_dim=512, n_blocks=6, temporal_mode="learned", patch_mode="nonoverlap",
        use_global=False, use_skip_decoder=False,
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # our own checkpoint, trusted
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded {path.name}: epoch={ckpt['epoch']} val_loss={ckpt['val_loss']:.5f} val_rmse={ckpt['val_rmse_K']:.3f}K")
    return model


def pick_patch_indices(n_want_land: int = 2, n_want_ocean: int = 1, n_want_coast: int = 1):
    frland_ds = xr.open_dataset(FRLAND_FILE)
    frland = frland_ds["FRLAND"].values
    frland_ds.close()

    with h5py.File(DATA_DIR / "val_mixed.h5", "r") as f:
        row0 = f["row0"][:]
        col0 = f["col0"][:]
        day_A = f["day_A"][:]
        Y = f["Y"]
        n = row0.shape[0]
        # use loss_mask coverage too, to avoid picking near-empty patches
        with h5py.File(DATA_DIR / "val_mixed_masks.h5", "r") as fm:
            loss_mask = fm["loss_mask"]
            land_fracs = np.zeros(n)
            cover_fracs = np.zeros(n)
            for i in range(n):
                r, c = row0[i], col0[i]
                land_fracs[i] = frland[r:r + PATCH_SIZE, c:c + PATCH_SIZE].mean()
                cover_fracs[i] = loss_mask[i, 0].mean()

    good = cover_fracs > 0.5  # well-covered target, so the ground truth itself is meaningful to look at
    land_idx = np.where(good & (land_fracs > 0.8))[0]
    ocean_idx = np.where(good & (land_fracs < 0.1))[0]
    coast_idx = np.where(good & (land_fracs > 0.3) & (land_fracs < 0.7))[0]

    rng = np.random.default_rng(7)
    chosen = []
    for idx_pool, k, label in [(land_idx, n_want_land, "land"), (ocean_idx, n_want_ocean, "ocean"),
                                (coast_idx, n_want_coast, "coast")]:
        if len(idx_pool) == 0:
            continue
        picks = rng.choice(idx_pool, size=min(k, len(idx_pool)), replace=False)
        for p in picks:
            chosen.append((int(p), label, float(land_fracs[p]), float(cover_fracs[p]),
                            day_A[p].decode(), int(row0[p]), int(col0[p])))
    return chosen


def main():
    norm_stats = json.loads((DATA_DIR / "norm_stats_pilot.json").read_text())
    x_mean = np.array(norm_stats["x_mean"], dtype=np.float32)
    x_std = np.array(norm_stats["x_std"], dtype=np.float32)
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)

    model_mixed = load_checkpoint(ROOT / "checkpoints_mixed_pilot_fixed" / "best_stairtr_mixed.pt", in_channels=13)
    model_ascdesc = load_checkpoint(ROOT / "checkpoints_ascdesc_pilot_fixed" / "best_stairtr_ascdesc.pt", in_channels=26)

    chosen = pick_patch_indices()
    print("Chosen patches:")
    for idx, label, lf, cf, day, r, c in chosen:
        print(f"  idx={idx} [{label}] land_frac={lf:.2f} coverage={cf:.2f} day={day} row0={r} col0={c}")

    with h5py.File(DATA_DIR / "val_mixed.h5", "r") as fmix, \
         h5py.File(DATA_DIR / "val_ascdesc.h5", "r") as fasc:

        for idx, label, lf, cf, day, r, c in chosen:
            x_mixed = fmix["X_gmi"][idx]      # [65,160,160]
            x_ascdesc = fasc["X_gmi"][idx]    # [130,160,160]
            y = fmix["Y"][idx]                # [13,160,160] (same Y in both files)

            x_mixed_t = torch.from_numpy(x_mixed).view(1, N_TEMPORAL, 13, PATCH_SIZE, PATCH_SIZE)
            x_ascdesc_t = torch.from_numpy(x_ascdesc).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            y_t = torch.from_numpy(y).view(1, 13, PATCH_SIZE, PATCH_SIZE)

            with torch.no_grad():
                pred_mixed = model_mixed(x_mixed_t).numpy()[0]       # [13,160,160] in [-1,1] space
                pred_ascdesc = model_ascdesc(x_ascdesc_t).numpy()[0]

            # input slot to display: target day's own (gappy) mixed-grid channels,
            # z-scored -> back to Kelvin. 0.0 after z-score ~= dummy-filled (no obs).
            input_slot_z = x_mixed[TARGET_SLOT * 13:(TARGET_SLOT + 1) * 13]  # [13,160,160]

            fig, axes = plt.subplots(len(SHOW_CHANNELS), 5, figsize=(20, 4.2 * len(SHOW_CHANNELS)))
            if len(SHOW_CHANNELS) == 1:
                axes = axes[None, :]

            for ci, chname in enumerate(SHOW_CHANNELS):
                ch = ALL_CHANNELS.index(chname)

                inp_k = unscale_zscore(input_slot_z[ch], x_mean[ch], x_std[ch])
                gt_k = unscale_percentile(y[ch], p1[ch], p99[ch])
                pm_k = unscale_percentile(pred_mixed[ch], p1[ch], p99[ch])
                pa_k = unscale_percentile(pred_ascdesc[ch], p1[ch], p99[ch])

                vmin = np.nanpercentile(gt_k, 2)
                vmax = np.nanpercentile(gt_k, 98)

                err_mixed = np.abs(pm_k - gt_k)
                err_ascdesc = np.abs(pa_k - gt_k)
                err_vmax = max(np.nanpercentile(err_mixed, 98), np.nanpercentile(err_ascdesc, 98), 1.0)

                panels = [
                    (inp_k, f"Input (t, gappy, mixed)", "viridis", vmin, vmax),
                    (gt_k, "Ground truth (Y)", "viridis", vmin, vmax),
                    (pm_k, "Mixed-model pred", "viridis", vmin, vmax),
                    (pa_k, "AscDesc-model pred", "viridis", vmin, vmax),
                    (err_ascdesc - err_mixed, "AscDesc err - Mixed err\n(blue=ascdesc better)", "RdBu_r", -err_vmax * 0.5, err_vmax * 0.5),
                ]

                for pi, (arr, title, cmap, lo, hi) in enumerate(panels):
                    ax = axes[ci, pi]
                    im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, origin="upper")
                    if ci == 0:
                        ax.set_title(title, fontsize=11)
                    if pi == 0:
                        ax.set_ylabel(chname, fontsize=12, fontweight="bold")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

            fig.suptitle(
                f"{label.upper()} patch  |  day={day}  row0={r} col0={c}  |  "
                f"land_frac={lf:.2f}  target_coverage={cf:.2f}",
                fontsize=13,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            out = FIG_DIR / f"inference_crop_{label}_idx{idx}.png"
            fig.savefig(out, dpi=110)
            plt.close(fig)
            print(f"saved {out}")


if __name__ == "__main__":
    main()
