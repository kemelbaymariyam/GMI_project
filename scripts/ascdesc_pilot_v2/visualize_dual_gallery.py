#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Crop-level gallery for the dual-output (asc+desc in, asc+desc out) STAIRTr
checkpoint, in the "Config 2" reference style: one row of temporal context
(t-2, t-1, target [masked], t+1, t+2), then prediction, ground truth (with
the scored region outlined), then the isolated scored-region-only panel --
duplicated into two stacked rows per example, one for the ascending pass
and one for the descending pass, since this model reconstructs both
separately rather than one blended target.

X_gmi slot order on disk is [target, t-2, t-1, t+1, t+2] (target must sit at
index 0 because the model always reads its output from that position) --
this script reorders columns for display only, to [t-2, t-1, target, t+1, t+2].

Ground truth for each pass is shown with real natural gaps as gray (that
pass genuinely never observed that pixel that day), using gap_mask_input's
per-pass natural-validity bitmap -- not just "whatever wasn't zero-filled".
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
DATA_DIR = ROOT / "data_dual"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")

# disk slot order -> chronological display order
DISK_ORDER_LABELS = ["target (masked)", "t-2", "t-1", "t+1", "t+2"]
DISPLAY_SLOT_IDX = [1, 2, 0, 3, 4]        # indices into the disk-order axis, in display order
DISPLAY_SLOT_LABELS = ["t-2", "t-1", "target (masked)", "t+1", "t+2"]

# (crop label, channel) -- vary both channel and crop across the gallery
EXAMPLES_PLAN = [
    ("land", "10V"),
    ("land", "89H"),
    ("ocean", "37H"),
    ("ocean", "166V"),
    ("coast", "183pm3V"),
]


def unscale_percentile(v, p1, p99):
    return (v + 1.0) / 2.0 * (p99 - p1) + p1


def unscale_zscore(v, mean, std):
    return v * std + mean


def load_checkpoint(path: Path) -> STAIRTr:
    model = STAIRTr(
        in_channels=26, out_channels=26, n_temporal=N_TEMPORAL,
        patch_size=16, img_size=160, enc_channels=8, d_model=128, n_heads=8,
        ffn_dim=512, n_blocks=6, temporal_mode="learned", patch_mode="nonoverlap",
        use_global=False, use_skip_decoder=False,
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded {path.name}: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K")
    return model


def pick_patch_indices():
    frland_ds = xr.open_dataset(FRLAND_FILE)
    frland = frland_ds["FRLAND"].values
    frland_ds.close()

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:
        row0 = f["row0"][:]
        col0 = f["col0"][:]
        day_A = f["day_A"][:]
        loss_mask = fm["loss_mask"]
        n = row0.shape[0]
        land_fracs = np.zeros(n)
        checkable_fracs = np.zeros(n)
        for i in range(n):
            r, c = row0[i], col0[i]
            land_fracs[i] = frland[r:r + PATCH_SIZE, c:c + PATCH_SIZE].mean()
            m = loss_mask[i]  # [2,P,P]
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


def masked_rmse(pred_k: np.ndarray, gt_k: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    diff2 = (pred_k[mask] - gt_k[mask]) ** 2
    return float(np.sqrt(diff2.mean()))


def main():
    norm_stats = json.loads((ROOT / "data" / "norm_stats_pilot.json").read_text())
    x_mean = np.array(norm_stats["x_mean"], dtype=np.float32)
    x_std = np.array(norm_stats["x_std"], dtype=np.float32)
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)

    model = load_checkpoint(ROOT / "checkpoints_ascdesc_dual" / "best_stairtr_dual.pt")

    chosen = pick_patch_indices()
    print("Chosen patches:")
    for idx, label, chname, lf, cf, day, r, c in chosen:
        print(f"  idx={idx} [{label}/{chname}] land_frac={lf:.2f} checkable={cf:.2f} day={day} row0={r} col0={c}")

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:

        for idx, label, chname, lf, cf, day, r, c in chosen:
            ch = ALL_CHANNELS.index(chname)

            x = f["X_gmi"][idx]                       # [130,160,160], disk slot order
            y = f["Y"][idx]                            # [26,160,160]: 0:13 asc truth, 13:26 desc truth
            gap_mask = fm["gap_mask_input"][idx]        # [5,2,160,160], disk slot order
            loss_mask = fm["loss_mask"][idx].astype(bool)  # [2,160,160]: 0=asc, 1=desc

            x_t = torch.from_numpy(x).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred = model(x_t).numpy()[0]            # [26,160,160]

            x_slots = x.reshape(N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)

            gt_asc_k = unscale_percentile(y[ch], p1[ch], p99[ch])
            gt_desc_k = unscale_percentile(y[13 + ch], p1[ch], p99[ch])
            pred_asc_k = unscale_percentile(pred[ch], p1[ch], p99[ch])
            pred_desc_k = unscale_percentile(pred[13 + ch], p1[ch], p99[ch])

            # natural (ever-observed-by-this-pass) validity, target day, from the stored diagnostic bitmap
            nat_valid_asc = gap_mask[0, 0].astype(bool)
            nat_valid_desc = gap_mask[0, 1].astype(bool)

            loss_asc, loss_desc = loss_mask[0], loss_mask[1]
            rmse_asc = masked_rmse(pred_asc_k, gt_asc_k, loss_asc)
            rmse_desc = masked_rmse(pred_desc_k, gt_desc_k, loss_desc)

            vmin = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 2)
            vmax = np.nanpercentile(np.where(nat_valid_asc, gt_asc_k, np.nan), 98)
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                vmin = np.nanpercentile(gt_asc_k, 2)
                vmax = np.nanpercentile(gt_asc_k, 98)
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad(color="#c8c8c8")

            fig, axes = plt.subplots(2, 8, figsize=(27, 7.2))

            for row_i, (pass_name, pred_k, gt_k, nat_valid, loss_pass) in enumerate([
                ("ASC", pred_asc_k, gt_asc_k, nat_valid_asc, loss_asc),
                ("DESC", pred_desc_k, gt_desc_k, nat_valid_desc, loss_desc),
            ]):
                half_ch_off = 0 if pass_name == "ASC" else 13

                # 5 temporal context panels, chronological order
                for col_i, disk_si in enumerate(DISPLAY_SLOT_IDX):
                    sl_z = x_slots[disk_si, half_ch_off + ch]
                    hidden = (sl_z == 0.0)
                    sl_k = unscale_zscore(sl_z, x_mean[ch], x_std[ch])
                    ax = axes[row_i, col_i]
                    ax.imshow(np.where(hidden, np.nan, sl_k), cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                    if row_i == 0:
                        ax.set_title(DISPLAY_SLOT_LABELS[col_i], fontsize=10)
                    ax.set_xticks([]); ax.set_yticks([])
                    if col_i == 0:
                        ax.set_ylabel(pass_name, fontsize=12, fontweight="bold")

                ax = axes[row_i, 5]
                ax.imshow(pred_k, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.set_title(f"Prediction ({pass_name})\nRMSE(scored)={masked_rmse(pred_k, gt_k, loss_pass):.2f}K"
                             if row_i == 0 else f"RMSE(scored)={masked_rmse(pred_k, gt_k, loss_pass):.2f}K",
                             fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

                ax = axes[row_i, 6]
                gt_display = np.where(nat_valid, gt_k, np.nan)
                im = ax.imshow(gt_display, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.contour(loss_pass.astype(float), levels=[0.5], colors="#ff3b3b", linewidths=1.2)
                ax.set_title("Ground truth\n(red = scored region)" if row_i == 0 else "(red = scored region)",
                              fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

                ax = axes[row_i, 7]
                isolated = np.where(loss_pass, gt_k, np.nan)
                ax.imshow(isolated, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.set_title(f"Scored region only\nn={int(loss_pass.sum())}px" if row_i == 0
                             else f"n={int(loss_pass.sum())}px", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

            cbar_ax = fig.add_axes([0.925, 0.15, 0.012, 0.65])
            fig.colorbar(im, cax=cbar_ax, label="K")

            fig.suptitle(
                f"{label.upper()}  |  {chname}  |  {day}  row0={r} col0={c}  |  land_frac={lf:.2f}  |  "
                f"ASC RMSE={rmse_asc:.2f}K  DESC RMSE={rmse_desc:.2f}K  |  "
                f"gray = hidden (context: natural gap; target: Approach-B mask; ground truth: pass never observed it)",
                fontsize=11,
            )
            fig.tight_layout(rect=[0, 0, 0.92, 0.93])
            out = FIG_DIR / f"dual_gallery_{label}_{chname}_idx{idx}.png"
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print(f"saved {out}  asc_rmse={rmse_asc:.3f}K desc_rmse={rmse_desc:.3f}K "
                  f"n_scored_asc={loss_asc.sum()} n_scored_desc={loss_desc.sum()}")


if __name__ == "__main__":
    main()
