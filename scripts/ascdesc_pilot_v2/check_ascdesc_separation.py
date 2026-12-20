#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostic: does the dual-output model actually distinguish ascending from
descending, or does it just collapse to near-identical outputs for both?

For every co-observed pixel (both passes genuinely had data that day),
compare:
  true_diff  = ground-truth asc  - ground-truth desc   (the real physical signal)
  pred_diff  = predicted   asc  - predicted   desc     (what the model outputs)

Reports, per channel, pooled over the full validation set:
  - RMS of true_diff   (how much real asc/desc contrast exists)
  - RMS of pred_diff    (how much contrast the model actually produces)
  - ratio pred/true RMS (near 0 = collapsing to one averaged output)
  - Pearson correlation(true_diff, pred_diff) (near 0 = no real structure
    learned even if the magnitude happens to match; near 1 = genuinely
    tracking the real asc/desc contrast pattern)
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_dual"

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
BATCH = 16


def unscale_percentile(v, p1, p99):
    return (v + 1.0) / 2.0 * (p99 - p1) + p1


def main():
    norm_stats = json.loads((ROOT / "data" / "norm_stats_pilot.json").read_text())
    p1 = torch.tensor(norm_stats["y_p1"], dtype=torch.float32).view(1, 13, 1, 1)
    p99 = torch.tensor(norm_stats["y_p99"], dtype=torch.float32).view(1, 13, 1, 1)

    model = STAIRTr(
        in_channels=26, out_channels=26, n_temporal=N_TEMPORAL,
        patch_size=16, img_size=160, enc_channels=8, d_model=128, n_heads=8,
        ffn_dim=512, n_blocks=6, temporal_mode="learned", patch_mode="nonoverlap",
        use_global=False, use_skip_decoder=False,
    )
    ckpt = torch.load(ROOT / "checkpoints_ascdesc_dual" / "best_stairtr_dual.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded best_stairtr_dual.pt: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K")

    n_ch = 13
    sum_true = np.zeros(n_ch, dtype=np.float64)
    sum_pred = np.zeros(n_ch, dtype=np.float64)
    sumsq_true = np.zeros(n_ch, dtype=np.float64)
    sumsq_pred = np.zeros(n_ch, dtype=np.float64)
    sum_cross = np.zeros(n_ch, dtype=np.float64)
    count = np.zeros(n_ch, dtype=np.float64)

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:

        n = f["X_gmi"].shape[0]
        for s in range(0, n, BATCH):
            e = min(s + BATCH, n)
            x = f["X_gmi"][s:e].astype(np.float32)
            y = f["Y"][s:e].astype(np.float32)
            gap = fm["gap_mask_input"][s:e, 0]  # [B,2,H,W] target-day natural validity, asc/desc

            b = e - s
            x_t = torch.from_numpy(x).view(b, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            with torch.no_grad():
                pred = model(x_t)  # [B,26,H,W]

            pred_asc_k = unscale_percentile(pred[:, :13], p1, p99).numpy()
            pred_desc_k = unscale_percentile(pred[:, 13:], p1, p99).numpy()
            gt_asc_k = unscale_percentile(torch.from_numpy(y[:, :13]), p1, p99).numpy()
            gt_desc_k = unscale_percentile(torch.from_numpy(y[:, 13:]), p1, p99).numpy()

            co_valid = (gap[:, 0] > 0) & (gap[:, 1] > 0)  # [B,H,W], both passes genuinely observed this pixel

            true_diff = gt_asc_k - gt_desc_k   # [B,13,H,W]
            pred_diff = pred_asc_k - pred_desc_k

            for c in range(n_ch):
                td = true_diff[:, c][co_valid]
                pd = pred_diff[:, c][co_valid]
                sum_true[c] += td.sum(); sum_pred[c] += pd.sum()
                sumsq_true[c] += (td.astype(np.float64) ** 2).sum()
                sumsq_pred[c] += (pd.astype(np.float64) ** 2).sum()
                sum_cross[c] += (td.astype(np.float64) * pd.astype(np.float64)).sum()
                count[c] += td.size

            print(f"  processed {e}/{n}", flush=True)

    print(f"\n{'channel':10s} {'true_RMS':>9s} {'pred_RMS':>9s} {'ratio':>7s} {'corr':>7s} {'n':>10s}")
    rows = []
    for c, chname in enumerate(ALL_CHANNELS):
        n_c = count[c]
        mean_true = sum_true[c] / n_c
        mean_pred = sum_pred[c] / n_c
        rms_true = np.sqrt(sumsq_true[c] / n_c)
        rms_pred = np.sqrt(sumsq_pred[c] / n_c)
        var_true = sumsq_true[c] / n_c - mean_true ** 2
        var_pred = sumsq_pred[c] / n_c - mean_pred ** 2
        cov = sum_cross[c] / n_c - mean_true * mean_pred
        corr = cov / np.sqrt(max(var_true, 1e-12) * max(var_pred, 1e-12))
        ratio = rms_pred / rms_true if rms_true > 0 else float("nan")
        rows.append({"channel": chname, "true_rms_K": float(rms_true), "pred_rms_K": float(rms_pred),
                      "ratio": float(ratio), "corr": float(corr), "n": int(n_c)})
        print(f"{chname:10s} {rms_true:9.3f} {rms_pred:9.3f} {ratio:7.3f} {corr:7.3f} {int(n_c):10d}")

    pooled_true = np.sqrt(sumsq_true.sum() / count.sum())
    pooled_pred = np.sqrt(sumsq_pred.sum() / count.sum())
    print(f"\n{'POOLED':10s} {pooled_true:9.3f} {pooled_pred:9.3f} {pooled_pred/pooled_true:7.3f}")

    out = {"pooled": {"true_rms_K": float(pooled_true), "pred_rms_K": float(pooled_pred),
                       "ratio": float(pooled_pred / pooled_true)},
           "per_channel": rows}
    (ROOT / "ascdesc_separation_check.json").write_text(json.dumps(out, indent=2))
    print(f"saved {ROOT / 'ascdesc_separation_check.json'}")


if __name__ == "__main__":
    main()
