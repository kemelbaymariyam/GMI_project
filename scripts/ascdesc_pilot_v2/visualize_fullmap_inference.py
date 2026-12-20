#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-map (mosaic across all patches of one validation day) inference preview,
using the FIXED (bug-corrected) checkpoints: mixed vs ascdesc, plus a literal
view of the "synthesized gap" (slot 0, always zero) so it's visible at scale
rather than just described.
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
    p1 = np.array(norm_stats["y_p1"], dtype=np.float32)
    p99 = np.array(norm_stats["y_p99"], dtype=np.float32)
    ch = ALL_CHANNELS.index(SHOW_CHANNEL)

    model_mixed = load_checkpoint(ROOT / "checkpoints_mixed_pilot_fixed" / "best_stairtr_mixed.pt", in_channels=13)
    model_ascdesc = load_checkpoint(ROOT / "checkpoints_ascdesc_pilot_fixed" / "best_stairtr_ascdesc.pt", in_channels=26)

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
        mosaic_input = np.zeros((H, W), dtype=np.float32)  # slot 0 is always 0 -- the synthesized gap
        mosaic_loss_mask = np.zeros((H, W), dtype=np.uint8)
        mosaic_mixed = np.full((H, W), np.nan, dtype=np.float32)
        mosaic_ascdesc = np.full((H, W), np.nan, dtype=np.float32)

        for i in idxs:
            r, c = int(row0_all[i]), int(col0_all[i])
            rr, cc = r - r_min, c - c_min

            y_patch = fmix["Y"][i, ch]  # [160,160], percentile-scaled
            y_k = unscale_percentile(y_patch, p1[ch], p99[ch])
            loss_mask = fmix_m["loss_mask"][i, 0]
            mosaic_gt[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = np.where(loss_mask > 0, y_k, np.nan)
            mosaic_loss_mask[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = loss_mask

            x_mixed = fmix["X_gmi"][i]
            x_ascdesc = fasc["X_gmi"][i]
            x_mixed_t = torch.from_numpy(x_mixed).view(1, N_TEMPORAL, 13, PATCH_SIZE, PATCH_SIZE)
            x_ascdesc_t = torch.from_numpy(x_ascdesc).view(1, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred_mixed = model_mixed(x_mixed_t).numpy()[0, ch]
                pred_ascdesc = model_ascdesc(x_ascdesc_t).numpy()[0, ch]
            mosaic_mixed[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = unscale_percentile(pred_mixed, p1[ch], p99[ch])
            mosaic_ascdesc[rr:rr + PATCH_SIZE, cc:cc + PATCH_SIZE] = unscale_percentile(pred_ascdesc, p1[ch], p99[ch])

    vmin = np.nanpercentile(mosaic_gt, 2)
    vmax = np.nanpercentile(mosaic_gt, 98)

    fig, axes = plt.subplots(4, 1, figsize=(16, 4 * 4.2))
    panels = [
        (mosaic_gt, f"Ground truth -- {SHOW_CHANNEL}, {TARGET_DAY} (real gaps shown as background)", "viridis", vmin, vmax),
        (mosaic_input, "Input slot 0 -- the \"synthesized gap\": ENTIRE target day forced to 0, regardless of real coverage", "Greys", -1, 1),
        (mosaic_mixed, "Mixed-model reconstruction (fixed checkpoint)", "viridis", vmin, vmax),
        (mosaic_ascdesc, "AscDesc-model reconstruction (fixed checkpoint)", "viridis", vmin, vmax),
    ]
    for ax, (arr, title, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, origin="upper", aspect="auto")
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

    fig.suptitle(f"Full-map mosaic ({len(idxs)} patches, {H}x{W}px) -- {SHOW_CHANNEL} -- {TARGET_DAY}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIG_DIR / f"fullmap_{TARGET_DAY}_{SHOW_CHANNEL}.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"saved {out}")

    # also save real-gap coverage fraction for context
    print(f"real target-day coverage over mosaic: {mosaic_loss_mask.mean():.2%}")


if __name__ == "__main__":
    main()
