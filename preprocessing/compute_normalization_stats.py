#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute per-channel normalization stats (mean, std) for X_gmi and Y, using
only valid pixels, from the TRAIN split only.

Validity definitions (see derive_masks_and_stats.py):
  - X_gmi channel validity: input_group_valid[:, group_idx] broadcast to the
    9 (S1) or 4 (S2) channels of that day-block. This excludes dummy-0-filled
    pixels in ALL 6 input days (not just t/t-1), so the 4 Gaussian-composite
    days' ~23% residual NaN doesn't pollute the stats.
  - Y channel validity: loss_mask[:, group_idx] broadcast the same way.

Run once on the train H5 + its masks file; reuse the resulting stats for both
train and val (val must never contribute to its own normalization stats).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def channel_to_group(ch: int, n_s1: int = 9) -> int:
    """Map a flat channel index within one 13-channel day/target block to 0 (S1) or 1 (S2)."""
    return 0 if ch < n_s1 else 1


def compute_stats(x_h5: Path, masks_h5: Path, out_json: Path) -> None:
    with h5py.File(x_h5, "r") as f, h5py.File(masks_h5, "r") as fm:
        n = f["X_gmi"].shape[0]
        n_in_ch = f["X_gmi"].shape[1]   # 78
        n_out_ch = f["Y"].shape[1]      # 13
        assert n_in_ch == 78 and n_out_ch == 13, f"unexpected channel counts {n_in_ch}, {n_out_ch}"

        x_sum = np.zeros(n_in_ch, dtype=np.float64)
        x_sumsq = np.zeros(n_in_ch, dtype=np.float64)
        x_count = np.zeros(n_in_ch, dtype=np.float64)

        y_sum = np.zeros(n_out_ch, dtype=np.float64)
        y_sumsq = np.zeros(n_out_ch, dtype=np.float64)
        y_count = np.zeros(n_out_ch, dtype=np.float64)

        batch = 2000
        for s in range(0, n, batch):
            e = min(s + batch, n)
            X = np.asarray(f["X_gmi"][s:e], dtype=np.float64)          # [b,78,H,W]
            Y = np.asarray(f["Y"][s:e], dtype=np.float64)              # [b,13,H,W]
            group_valid = np.asarray(fm["input_group_valid"][s:e])     # [b,12,H,W]
            loss_mask = np.asarray(fm["loss_mask"][s:e])               # [b,2,H,W]

            for day in range(6):
                for grp in range(2):  # 0=S1(9ch), 1=S2(4ch)
                    gv = group_valid[:, day * 2 + grp].astype(bool)     # [b,H,W]
                    ch_lo = day * 13 + (0 if grp == 0 else 9)
                    ch_hi = day * 13 + (9 if grp == 0 else 13)
                    for ch in range(ch_lo, ch_hi):
                        vals = X[:, ch][gv]
                        x_sum[ch] += vals.sum()
                        x_sumsq[ch] += (vals ** 2).sum()
                        x_count[ch] += vals.size

            for grp in range(2):
                lm = loss_mask[:, grp].astype(bool)
                ch_lo = 0 if grp == 0 else 9
                ch_hi = 9 if grp == 0 else 13
                for ch in range(ch_lo, ch_hi):
                    vals = Y[:, ch][lm]
                    y_sum[ch] += vals.sum()
                    y_sumsq[ch] += (vals ** 2).sum()
                    y_count[ch] += vals.size

            print(f"  {e}/{n} rows processed", flush=True)

    x_mean = x_sum / np.maximum(x_count, 1)
    x_var = x_sumsq / np.maximum(x_count, 1) - x_mean ** 2
    x_std = np.sqrt(np.maximum(x_var, 1e-12))

    y_mean = y_sum / np.maximum(y_count, 1)
    y_var = y_sumsq / np.maximum(y_count, 1) - y_mean ** 2
    y_std = np.sqrt(np.maximum(y_var, 1e-12))

    stats = {
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "x_valid_count": x_count.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "y_valid_count": y_count.tolist(),
        "source_x_h5": str(x_h5),
        "source_masks_h5": str(masks_h5),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as fo:
        json.dump(stats, fo, indent=2)
    print(f"Saved stats to {out_json}")
    print(f"x_mean range: [{x_mean.min():.2f}, {x_mean.max():.2f}]  x_std range: [{x_std.min():.2f}, {x_std.max():.2f}]")
    print(f"y_mean range: [{y_mean.min():.2f}, {y_mean.max():.2f}]  y_std range: [{y_std.min():.2f}, {y_std.max():.2f}]")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute per-channel normalization stats from valid pixels, train split only")
    p.add_argument("--train-h5", type=Path, required=True)
    p.add_argument("--train-masks-h5", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    compute_stats(args.train_h5, args.train_masks_h5, args.out_json)
