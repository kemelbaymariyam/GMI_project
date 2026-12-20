#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proper input/ground-truth/output/evaluation gallery for the corrected (v3,
donor-overlay masking + AdamW) STAIRTr pilot checkpoints.

For each example patch, shows:
  - all 5 temporal input slots as the model actually sees them: t-2, t-1,
    target (donor-overlay masked -- real data visible except a borrowed-gap
    patch, shown as light gray), t+1, t+2
  - ground truth, with the loss-mask (genuinely checkable) region outlined
  - both models' predictions
  - per-example RMSE for both models, computed ONLY over loss_mask pixels
    (the same metric used in training/validation)
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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

PATCH_SIZE = 160
N_TEMPORAL = 5
SLOT_LABELS = ["t-2", "t-1", "target (donor-masked)", "t+1", "t+2"]

FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")

# one representative channel per example, for variety
EXAMPLES_PLAN = [
    ("land", "10V"),
    ("land", "89H"),
    ("ocean", "166V"),
    ("coast", "183pm3V"),
]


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
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded {path.name}: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K")
    return model


def pick_patch_indices():
    frland_ds = xr.open_dataset(FRLAND_FILE)
    frland = frland_ds["FRLAND"].values
    frland_ds.close()

    with h5py.File(DATA_DIR / "val_mixed.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_mixed_masks.h5", "r") as fm:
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
            checkable_fracs[i] = loss_mask[i, 0].mean()

    # require a reasonable number of genuinely-checkable (donor-hidden) pixels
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
    norm_stats = json.loads((DATA_DIR / "norm_stats_pilot.json").read_text())
    x_mean = np.array(norm_stats["x_mean"], dtype=np.float32)
    x_std = np.array(norm_stats["x_std"], dtype=np.float32)
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)

    model_mixed = load_checkpoint(ROOT / "checkpoints_mixed_pilot_v3" / "best_stairtr_mixed.pt", in_channels=13)
    model_ascdesc = load_checkpoint(ROOT / "checkpoints_ascdesc_pilot_v3" / "best_stairtr_ascdesc.pt", in_channels=26)

    chosen = pick_patch_indices()
    print("Chosen patches:")
    for idx, label, chname, lf, cf, day, r, c in chosen:
        print(f"  idx={idx} [{label}/{chname}] land_frac={lf:.2f} checkable={cf:.2f} day={day} row0={r} col0={c}")

    with h5py.File(DATA_DIR / "val_mixed.h5", "r") as fmix, \
         h5py.File(DATA_DIR / "val_mixed_masks.h5", "r") as fmix_m, \
         h5py.File(DATA_DIR / "val_ascdesc.h5", "r") as fasc:

        for idx, label, chname, lf, cf, day, r, c in chosen:
            ch = ALL_CHANNELS.index(chname)

            x_mixed = fmix["X_gmi"][idx]       # [65,160,160]
            x_ascdesc = fasc["X_gmi"][idx]     # [130,160,160]
            y = fmix["Y"][idx]                 # [13,160,160]
            loss_mask = fmix_m["loss_mask"][idx, 0].astype(bool)  # [160,160]

            x_mixed_t = torch.from_numpy(x_mixed).view(1, N_TEMPORAL, 13, PATCH_SIZE, PATCH_SIZE)
            x_ascdesc_t = torch.from_numpy(x_ascdesc).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)

            with torch.no_grad():
                pred_mixed = model_mixed(x_mixed_t).numpy()[0, ch]
                pred_ascdesc = model_ascdesc(x_ascdesc_t).numpy()[0, ch]

            gt_k = unscale_percentile(y[ch], p1[ch], p99[ch])
            pm_k = unscale_percentile(pred_mixed, p1[ch], p99[ch])
            pa_k = unscale_percentile(pred_ascdesc, p1[ch], p99[ch])

            rmse_mixed = masked_rmse(pm_k, gt_k, loss_mask)
            rmse_ascdesc = masked_rmse(pa_k, gt_k, loss_mask)

            # 5 input slots, all in real Kelvin, zero (dummy) pixels shown as light gray
            input_slots_k = []
            input_slots_hidden = []
            for si in range(N_TEMPORAL):
                sl_z = x_mixed[si * 13:(si + 1) * 13, :, :][ch]
                hidden = (sl_z == 0.0)
                sl_k = unscale_zscore(sl_z, x_mean[ch], x_std[ch])
                input_slots_k.append(sl_k)
                input_slots_hidden.append(hidden)

            vmin = np.nanpercentile(gt_k, 2)
            vmax = np.nanpercentile(gt_k, 98)
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad(color="#c8c8c8")

            fig, axes = plt.subplots(1, 8, figsize=(27, 3.6))

            for si in range(N_TEMPORAL):
                arr = np.where(input_slots_hidden[si], np.nan, input_slots_k[si])
                ax = axes[si]
                im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
                ax.set_title(SLOT_LABELS[si], fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

            ax = axes[5]
            im = ax.imshow(gt_k, cmap="viridis", vmin=vmin, vmax=vmax, origin="upper")
            ax.contour(loss_mask.astype(float), levels=[0.5], colors="#ff3b3b", linewidths=1.2)
            ax.set_title("Ground truth\n(red = scored region)", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

            ax = axes[6]
            ax.imshow(pm_k, cmap="viridis", vmin=vmin, vmax=vmax, origin="upper")
            ax.set_title(f"Mixed pred\nRMSE(scored)={rmse_mixed:.2f}K", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

            ax = axes[7]
            ax.imshow(pa_k, cmap="viridis", vmin=vmin, vmax=vmax, origin="upper")
            ax.set_title(f"AscDesc pred\nRMSE(scored)={rmse_ascdesc:.2f}K", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

            cbar_ax = fig.add_axes([0.925, 0.15, 0.012, 0.65])
            fig.colorbar(im, cax=cbar_ax, label="K")

            fig.suptitle(
                f"{label.upper()}  |  {chname}  |  {day}  row0={r} col0={c}  |  "
                f"land_frac={lf:.2f}  checkable_frac={cf:.2f}  |  "
                f"gray = hidden from model (natural gap or donor overlay)",
                fontsize=11,
            )
            fig.tight_layout(rect=[0, 0, 0.92, 0.88])
            out = FIG_DIR / f"v3_gallery_{label}_{chname}_idx{idx}.png"
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print(f"saved {out}  mixed_rmse={rmse_mixed:.3f}K ascdesc_rmse={rmse_ascdesc:.3f}K n_scored={loss_mask.sum()}")


if __name__ == "__main__":
    main()
