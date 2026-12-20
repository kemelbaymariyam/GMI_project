#!/usr/bin/env python3
"""Compute normalization stats for the asc/desc pilot, from the TRAIN split only.

Mirrors the project's existing compute_normalization_stats.py convention:
per-channel mean/std, computed only over valid (non-sentinel) pixels.

X_gmi layout per slot (28ch): [0:13]=asc Tc, [13:26]=desc Tc, [26]=asc
sunLocalTime, [27]=desc sunLocalTime. Y layout (26ch): [0:13]=asc, [13:26]=desc.
"""
import argparse
import json

import h5py
import numpy as np


def masked_mean_std(arr: np.ndarray, sentinel: float = 0.0):
    # arr: (N, C, H, W); treat exact 0.0 as missing (matches storage convention)
    valid = arr != sentinel
    means, stds = [], []
    for ch in range(arr.shape[1]):
        v = arr[:, ch][valid[:, ch]]
        if v.size == 0:
            means.append(0.0); stds.append(1.0)
        else:
            means.append(float(v.mean())); stds.append(float(v.std() + 1e-6))
    return means, stds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-h5", required=True)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    f = h5py.File(args.train_h5, "r")
    X = f["X_gmi"][:]  # (N,5,28,H,W)
    Y = f["Y"][:]      # (N,26,H,W)

    # pool across samples and the 5 temporal slots (same physical channel meaning in each slot)
    X_pooled = X.reshape(-1, X.shape[2], X.shape[3], X.shape[4])

    x_mean, x_std = masked_mean_std(X_pooled)
    y_mean, y_std = masked_mean_std(Y)

    stats = {
        "x_mean": x_mean, "x_std": x_std,
        "y_mean": y_mean, "y_std": y_std,
        "x_channel_layout": ["asc_Tc_0..12", "desc_Tc_13..25", "asc_sunLocalTime_26", "desc_sunLocalTime_27"],
        "y_channel_layout": ["asc_Tc_0..12", "desc_Tc_13..25"],
        "source_h5": args.train_h5,
        "n_samples": int(X.shape[0]),
    }
    with open(args.output_json, "w") as fh:
        json.dump(stats, fh, indent=2)
    print(f"Wrote {args.output_json}")
    print("x_mean:", [round(v, 2) for v in x_mean])
    print("x_std:", [round(v, 2) for v in x_std])
    print("y_mean:", [round(v, 2) for v in y_mean])
    print("y_std:", [round(v, 2) for v in y_std])


if __name__ == "__main__":
    main()
