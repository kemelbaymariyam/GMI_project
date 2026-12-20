#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical per-channel evaluator for the corrected (v3) STAIRTr pilot
checkpoints: runs both models over the FULL validation set (2,016 patches,
16 days, pooled -- not cherry-picked examples) and reports pooled RMSE,
per-channel RMSE, and a land/ocean breakdown, mixed vs ascdesc.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
import xarray as xr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")
BATCH = 16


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
    print(f"loaded {path.name}: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K", flush=True)
    return model


def main():
    norm_stats = json.loads((DATA_DIR / "norm_stats_pilot.json").read_text())
    p1 = torch.tensor(norm_stats["y_p1"], dtype=torch.float32).view(1, 13, 1, 1)
    p99 = torch.tensor(norm_stats["y_p99"], dtype=torch.float32).view(1, 13, 1, 1)

    model_mixed = load_checkpoint(ROOT / "checkpoints_mixed_pilot_v3" / "best_stairtr_mixed.pt", in_channels=13)
    model_ascdesc = load_checkpoint(ROOT / "checkpoints_ascdesc_pilot_v3" / "best_stairtr_ascdesc.pt", in_channels=26)

    frland_ds = xr.open_dataset(FRLAND_FILE)
    frland = frland_ds["FRLAND"].values
    frland_ds.close()

    sumsq_mixed_ch = np.zeros(13, dtype=np.float64)
    sumsq_ascdesc_ch = np.zeros(13, dtype=np.float64)
    n_ch = np.zeros(13, dtype=np.float64)

    sumsq_mixed_land = 0.0
    sumsq_ascdesc_land = 0.0
    n_land = 0.0
    sumsq_mixed_ocean = 0.0
    sumsq_ascdesc_ocean = 0.0
    n_ocean = 0.0

    with h5py.File(DATA_DIR / "val_mixed.h5", "r") as fmix, \
         h5py.File(DATA_DIR / "val_mixed_masks.h5", "r") as fmix_m, \
         h5py.File(DATA_DIR / "val_ascdesc.h5", "r") as fasc:

        n = fmix["X_gmi"].shape[0]
        row0_all = fmix["row0"][:]
        col0_all = fmix["col0"][:]

        for s in range(0, n, BATCH):
            e = min(s + BATCH, n)
            x_mixed = fmix["X_gmi"][s:e].astype(np.float32)
            x_ascdesc = fasc["X_gmi"][s:e].astype(np.float32)
            y = fmix["Y"][s:e].astype(np.float32)
            loss_mask = fmix_m["loss_mask"][s:e].astype(np.float32)

            b = e - s
            x_mixed_t = torch.from_numpy(x_mixed).view(b, N_TEMPORAL, 13, PATCH_SIZE, PATCH_SIZE)
            x_ascdesc_t = torch.from_numpy(x_ascdesc).view(b, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            y_t = torch.from_numpy(y)
            m_t = torch.from_numpy(loss_mask)

            with torch.no_grad():
                pred_mixed = model_mixed(x_mixed_t)
                pred_ascdesc = model_ascdesc(x_ascdesc_t)

            def unscale(v):
                return (v + 1.0) / 2.0 * (p99 - p1) + p1

            pm_k = unscale(pred_mixed)
            pa_k = unscale(pred_ascdesc)
            y_k = unscale(y_t)
            weight = m_t.expand_as(y_k)

            diff2_m = ((pm_k - y_k) ** 2 * weight).numpy()
            diff2_a = ((pa_k - y_k) ** 2 * weight).numpy()
            w_np = weight.numpy()

            sumsq_mixed_ch += diff2_m.sum(axis=(0, 2, 3))
            sumsq_ascdesc_ch += diff2_a.sum(axis=(0, 2, 3))
            n_ch += w_np.sum(axis=(0, 2, 3))

            # land/ocean breakdown (per-patch land fraction -> hard land/ocean call)
            for bi in range(b):
                r, c = int(row0_all[s + bi]), int(col0_all[s + bi])
                patch_frland = frland[r:r + PATCH_SIZE, c:c + PATCH_SIZE]
                is_land = patch_frland >= 0.9
                is_ocean = patch_frland <= 0.1

                w_bi = w_np[bi, 0]  # [H,W], same mask broadcast across channels -> use channel 0's weight map
                dm_bi = diff2_m[bi].sum(axis=0)  # sum over channels, [H,W] -- not quite right scale but consistent ratio
                da_bi = diff2_a[bi].sum(axis=0)

                land_mask = is_land & (w_bi > 0)
                ocean_mask = is_ocean & (w_bi > 0)

                if land_mask.any():
                    sumsq_mixed_land += float(diff2_m[bi][:, land_mask].sum())
                    sumsq_ascdesc_land += float(diff2_a[bi][:, land_mask].sum())
                    n_land += float(w_np[bi][:, land_mask].sum())
                if ocean_mask.any():
                    sumsq_mixed_ocean += float(diff2_m[bi][:, ocean_mask].sum())
                    sumsq_ascdesc_ocean += float(diff2_a[bi][:, ocean_mask].sum())
                    n_ocean += float(w_np[bi][:, ocean_mask].sum())

            print(f"  processed {e}/{n}", flush=True)

    print("\n=== Per-channel RMSE (pooled across all 2016 val patches) ===")
    print(f"{'channel':10s} {'mixed_K':>10s} {'ascdesc_K':>10s} {'diff_K':>10s}  n_scored")
    rows = []
    for i, chname in enumerate(ALL_CHANNELS):
        rm = np.sqrt(sumsq_mixed_ch[i] / n_ch[i]) if n_ch[i] > 0 else float("nan")
        ra = np.sqrt(sumsq_ascdesc_ch[i] / n_ch[i]) if n_ch[i] > 0 else float("nan")
        rows.append((chname, rm, ra, ra - rm, int(n_ch[i])))
        print(f"{chname:10s} {rm:10.3f} {ra:10.3f} {ra - rm:+10.3f}  {int(n_ch[i])}")

    pooled_mixed = np.sqrt(sumsq_mixed_ch.sum() / n_ch.sum())
    pooled_ascdesc = np.sqrt(sumsq_ascdesc_ch.sum() / n_ch.sum())
    print(f"\n{'POOLED (13ch)':10s} {pooled_mixed:10.3f} {pooled_ascdesc:10.3f} {pooled_ascdesc - pooled_mixed:+10.3f}  {int(n_ch.sum())}")

    print("\n=== Land vs ocean (pooled across all channels) ===")
    rml = np.sqrt(sumsq_mixed_land / n_land) if n_land > 0 else float("nan")
    ral = np.sqrt(sumsq_ascdesc_land / n_land) if n_land > 0 else float("nan")
    print(f"{'land':10s} {rml:10.3f} {ral:10.3f} {ral - rml:+10.3f}  {int(n_land)}")
    rmo = np.sqrt(sumsq_mixed_ocean / n_ocean) if n_ocean > 0 else float("nan")
    rao = np.sqrt(sumsq_ascdesc_ocean / n_ocean) if n_ocean > 0 else float("nan")
    print(f"{'ocean':10s} {rmo:10.3f} {rao:10.3f} {rao - rmo:+10.3f}  {int(n_ocean)}")

    out = {
        "pooled": {"mixed_K": float(pooled_mixed), "ascdesc_K": float(pooled_ascdesc), "n": int(n_ch.sum())},
        "per_channel": [{"channel": r[0], "mixed_K": r[1], "ascdesc_K": r[2], "diff_K": r[3], "n": r[4]} for r in rows],
        "land": {"mixed_K": float(rml), "ascdesc_K": float(ral), "n": int(n_land)},
        "ocean": {"mixed_K": float(rmo), "ascdesc_K": float(rao), "n": int(n_ocean)},
    }
    (ROOT / "v3_per_channel_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {ROOT / 'v3_per_channel_eval.json'}")


if __name__ == "__main__":
    main()
