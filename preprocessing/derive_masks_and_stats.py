#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Derive gap-mask and loss-mask arrays for an existing patch H5, without
touching X_gmi/Y at all.

Uses the (source_file, patch_rc) provenance already stored in the H5 to
re-read the raw, pre-cnnprep merged files (model_io_daily_fullglobal/),
which still preserve the true NaN pattern that model_io_daily_fullglobal_cnnprep/
overwrote with nearest-neighbor padding + a dummy value.

For each patch this produces:
  - gap_mask_input   [4,  H, W]: 1=observed, 0=filled, for {t_S1, t_S2, tm1_S1, tm1_S2}
      (the two "with_gaps" input days, split by swath group since S1's 9
      channels and S2's 4 channels have different footprints)
  - input_group_valid [12, H, W]: same 1=observed/0=filled split, for all
      6 input days x 2 swath groups. Not fed to the model as input; used only
      to compute correct per-channel normalization stats (so dummy-filled
      values in the 4 Gaussian-composite days don't pollute the mean/std).
  - loss_mask        [2,  H, W]: 1=score this pixel, 0=exclude, for {S1, S2}
      target groups. This is simply "is the raw target finite" -- it already
      covers both permanently-invalid-latitude pixels and pixels with no
      information even in the +-2 day window, with no separate lat threshold
      needed here.

Day-block validity within input_GMI's 78 channels is defined per swath group
via `.all()` across that group's channels (they agree ~99.998-100% of the
time in practice; `.all()` is the conservative choice).

Efficiency: repeatedly calling .isel(...).values on a lazily-opened xarray
DataArray per patch is the dominant cost (measured ~186 ms/patch -- ~19h for
360k patches). Loading each day's full input_GMI/target_GMI array into RAM
ONCE and slicing with plain numpy indexing drops this to ~0.06 ms/patch
(~1.5h total, dominated by the one full-day read per unique day instead).
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import xarray as xr


def group_validity(day_block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """day_block: [13, H, W] raw (NaN-preserving). Returns (s1_valid, s2_valid) as float32 0/1."""
    valid = np.isfinite(day_block)
    s1_valid = valid[:9].all(axis=0).astype(np.float32)
    s2_valid = valid[9:].all(axis=0).astype(np.float32)
    return s1_valid, s2_valid


def derive_for_h5(
    h5_path: Path,
    out_path: Path,
    raw_root_marker: str,
    cnnprep_root_marker: str,
    log_every_days: int = 50,
) -> None:
    with h5py.File(h5_path, "r") as f:
        n = f["X_gmi"].shape[0]
        patch_size = int(f.attrs.get("patch_size", 40))
        src = [s.decode() for s in f["source_file"][:]]
        rc = f["patch_rc"][:]

    by_file: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(src):
        by_file[s].append(i)

    print(f"{h5_path}: n={n}, unique source days={len(by_file)}", flush=True)

    gap_mask_input = np.zeros((n, 4, patch_size, patch_size), dtype=np.float32)
    input_group_valid = np.zeros((n, 12, patch_size, patch_size), dtype=np.float32)
    loss_mask = np.zeros((n, 2, patch_size, patch_size), dtype=np.float32)

    t0 = time.time()
    for day_idx_outer, (src_cnnprep, rows) in enumerate(by_file.items(), start=1):
        src_raw = src_cnnprep.replace(cnnprep_root_marker, raw_root_marker)
        ds = xr.open_dataset(src_raw)
        xg_full = ds["input_GMI"].values   # [78, lat, lon], real NaN preserved
        tg_full = ds["target_GMI"].values  # [13, lat, lon], real NaN preserved
        ds.close()

        for i in rows:
            r, c = int(rc[i, 0]), int(rc[i, 1])
            xg_patch = xg_full[:, r:r + patch_size, c:c + patch_size]
            tg_patch = tg_full[:, r:r + patch_size, c:c + patch_size]

            for day_idx in range(6):
                block = xg_patch[day_idx * 13:(day_idx + 1) * 13]
                s1v, s2v = group_validity(block)
                input_group_valid[i, day_idx * 2] = s1v
                input_group_valid[i, day_idx * 2 + 1] = s2v
                if day_idx == 4:      # t-1 ("with_gaps")
                    gap_mask_input[i, 2] = s1v
                    gap_mask_input[i, 3] = s2v
                elif day_idx == 5:    # t ("with_gaps")
                    gap_mask_input[i, 0] = s1v
                    gap_mask_input[i, 1] = s2v

            tvalid = np.isfinite(tg_patch)
            loss_mask[i, 0] = tvalid[:9].all(axis=0).astype(np.float32)
            loss_mask[i, 1] = tvalid[9:].all(axis=0).astype(np.float32)

        if day_idx_outer % log_every_days == 0 or day_idx_outer == len(by_file):
            elapsed = time.time() - t0
            avg = elapsed / day_idx_outer
            remain = avg * (len(by_file) - day_idx_outer)
            print(
                f"  [{day_idx_outer}/{len(by_file)}] days done, "
                f"elapsed={elapsed/60:.1f}min, ETA={remain/60:.1f}min",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as fo:
        fo.create_dataset("gap_mask_input", data=gap_mask_input, compression="lzf")
        fo.create_dataset("input_group_valid", data=input_group_valid, compression="lzf")
        fo.create_dataset("loss_mask", data=loss_mask, compression="lzf")
        fo.attrs["gap_mask_input_order"] = "t_S1,t_S2,tm1_S1,tm1_S2"
        fo.attrs["input_group_valid_order"] = (
            "day0_S1,day0_S2,day1_S1,day1_S2,day2_S1,day2_S2,day3_S1,day3_S2,"
            "day4_S1,day4_S2,day5_S1,day5_S2 "
            "(day0..3=t-5..t-2 gaussian, day4=t-1 with_gaps, day5=t with_gaps)"
        )
        fo.attrs["loss_mask_order"] = "S1,S2"
        fo.attrs["source_h5"] = str(h5_path)

    print(f"Saved {out_path}  total time {(time.time()-t0)/60:.1f} min", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Derive gap/loss masks for an existing patch H5")
    p.add_argument("--h5", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-root-marker", type=str, default="model_io_daily_fullglobal")
    p.add_argument("--cnnprep-root-marker", type=str, default="model_io_daily_fullglobal_cnnprep")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    derive_for_h5(args.h5, args.out, args.raw_root_marker, args.cnnprep_root_marker)
