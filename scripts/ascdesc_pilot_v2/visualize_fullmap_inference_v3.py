#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-map (mosaic across all patches of one validation day) inference, using
the corrected v3 (donor-overlay + AdamW) checkpoints, with a proper view of
the donor-masked input (mostly real data, gray = hidden) and the genuinely
scored region.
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

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
NY_FULL, NX_FULL = 1440, 2880

TARGET_DAY = "2021-10-21"
SHOW_CHANNEL = "89H"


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


def main():
    norm_stats = json.loads((DATA_DIR / "norm_stats_pilot.json").read_text())
    x_mean = np.array(norm_stats["x_mean"], dtype=np.float32)
    x_std = np.array(norm_stats["x_std"], dtype=np.float32)
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)
    ch = ALL_CHANNELS.index(SHOW_CHANNEL)

    model_mixed = load_checkpoint(ROOT / "checkpoints_mixed_pilot_v3" / "best_stairtr_mixed.pt", in_channels=13)
    model_ascdesc = load_checkpoint(ROOT / "checkpoints_ascdesc_pilot_v3" / "best_stairtr_ascdesc.pt", in_channels=26)

    with h5py.File(DATA_DIR / "val_mixed.h5", "r") as fmix, \
         h5py.File(DATA_DIR / "val_mixed_masks.h5", "r") as fmix_m, \
         h5py.File(DATA_DIR / "val_ascdesc.h5", "r") as fasc:

        day_A = np.array([d.decode() for d in fmix["day_A"][:]])
        idxs = np.where(day_A == TARGET_DAY)[0]
        print(f"{len(idxs)} patches found for {TARGET_DAY}")

        row0_all = fmix["row0"][:]
        col0_all = fmix["col0"][:]
        rows = sorted(set(int(row0_all[i]) for i in idxs))
        cols = sorted(set(int(col0_all[i]) for i in idxs))
        r_min, r_max = min(rows), max(rows) + PATCH_SIZE
        c_min, c_max = min(cols), max(cols) + PATCH_SIZE
        H, W = r_max - r_min, c_max - c_min
        print(f"mosaic extent: rows [{r_min}:{r_max}] cols [{c_min}:{c_max}] -> {H}x{W}")

        mosaic_gt = np.full((H, W), np.nan, dtype=np.float32)
        mosaic_input = np.full((H, W), np.nan, dtype=np.float32)  # donor-masked target slot, real Kelvin
        mosaic_scored = np.zeros((H, W), dtype=np.uint8)
        mosaic_mixed = np.full((H, W), np.nan, dtype=np.float32)
        mosaic_ascdesc = np.full((H, W), np.nan, dtype=np.float32)

        sumsq_mixed, sumsq_ascdesc, n_scored_total = 0.0, 0.0, 0

        for i in idxs:
            r, c = int(row0_all[i]), int(col0_all[i])
            rr, cc = r - r_min, c - c_min

            y_patch = fmix["Y"][i, ch]
            y_k = unscale_percentile(y_patch, p1[ch], p99[ch])
            loss_mask = fmix_m["loss_mask"][i, 0].astype(bool)
            mosaic_gt[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = y_k
            mosaic_scored[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = loss_mask

            x_mixed = fmix["X_gmi"][i]
            x_ascdesc = fasc["X_gmi"][i]

            target_slot_z = x_mixed[0:13][ch]
            hidden = (target_slot_z == 0.0)
            target_slot_k = unscale_zscore(target_slot_z, x_mean[ch], x_std[ch])
            mosaic_input[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = np.where(hidden, np.nan, target_slot_k)

            x_mixed_t = torch.from_numpy(x_mixed).view(1, N_TEMPORAL, 13, PATCH_SIZE, PATCH_SIZE)
            x_ascdesc_t = torch.from_numpy(x_ascdesc).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred_mixed = model_mixed(x_mixed_t).numpy()[0, ch]
                pred_ascdesc = model_ascdesc(x_ascdesc_t).numpy()[0, ch]
            pm_k = unscale_percentile(pred_mixed, p1[ch], p99[ch])
            pa_k = unscale_percentile(pred_ascdesc, p1[ch], p99[ch])
            mosaic_mixed[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = pm_k
            mosaic_ascdesc[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = pa_k

            if loss_mask.sum() > 0:
                sumsq_mixed += float(((pm_k[loss_mask] - y_k[loss_mask]) ** 2).sum())
                sumsq_ascdesc += float(((pa_k[loss_mask] - y_k[loss_mask]) ** 2).sum())
                n_scored_total += int(loss_mask.sum())

    rmse_mixed = np.sqrt(sumsq_mixed / n_scored_total)
    rmse_ascdesc = np.sqrt(sumsq_ascdesc / n_scored_total)
    print(f"Full-map ({TARGET_DAY}, {SHOW_CHANNEL}) scored RMSE: "
          f"mixed={rmse_mixed:.3f}K ascdesc={rmse_ascdesc:.3f}K n_scored={n_scored_total}")

    vmin = np.nanpercentile(mosaic_gt, 2)
    vmax = np.nanpercentile(mosaic_gt, 98)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#c8c8c8")

    fig, axes = plt.subplots(4, 1, figsize=(16, 4 * 4.2))
    panels = [
        (mosaic_input, f"Model's input, target slot -- {SHOW_CHANNEL} ({TARGET_DAY})\n"
                        f"mostly REAL target-day data; gray = hidden (natural gap or donor overlay)"),
        (mosaic_gt, "Ground truth (full real coverage that day)"),
        (mosaic_mixed, f"Mixed-model reconstruction  --  scored RMSE={rmse_mixed:.2f}K"),
        (mosaic_ascdesc, f"AscDesc-model reconstruction  --  scored RMSE={rmse_ascdesc:.2f}K"),
    ]
    for ax, (arr, title) in zip(axes, panels):
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", aspect="auto")
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="K")

    # outline the scored region on the ground-truth panel
    axes[1].contour(mosaic_scored.astype(float), levels=[0.5], colors="#ff3b3b", linewidths=0.6)

    fig.suptitle(
        f"Full-map mosaic, corrected (v3) checkpoints -- {len(idxs)} patches, {H}x{W}px -- "
        f"{SHOW_CHANNEL} -- {TARGET_DAY}",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIG_DIR / f"v3_fullmap_{TARGET_DAY}_{SHOW_CHANNEL}.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
