#!/usr/bin/env python3
"""Build train/val crop H5s for the ascending/descending-separated STAIR-Tr pilot.

Per-slot input channel layout (28ch): 13 ascending Tc + 13 descending Tc +
1 ascending sunLocalTime (real per-pixel field, not a broadcast scalar -- the
diagnostic grids already store a full per-pixel local-time field) + 1
descending sunLocalTime. 5 temporal slots, target-first ordering:
  slot 0 = target day (offset 0)
  slot 1 = offset -2
  slot 2 = offset -1
  slot 3 = offset +1
  slot 4 = offset +2

Target Y (26ch): 13 ascending + 13 descending, target day only.
loss_mask (2ch): one mask per pass, each = (Y valid: any of that pass's 13ch
finite) & (that pass's target-day input slot was hidden there, including
donor-borrowed extra_hide pixels).

Donor/"extra_hide" mechanism (re-implemented per the plan -- the original
code doesn't survive on disk, only its effect in the existing production
data): for each pass independently, borrow day+1's (falling back to day-1
near a month-block edge) real gap pattern for that SAME pass and punch it
into the target day's own input slot too, on top of its natural gaps. This
manufactures extra checkable held-out pixels for the loss.

Candidate-sampling conventions (lat band, coverage gate, chunking) are
carried over verbatim from the verified sibling script
/lustre/home/mariyam/GMI_project/scripts/build_train_h5.py.
"""
from __future__ import annotations

import argparse
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import xarray as xr

GRID_ROOT = Path("/lustre/home/mariyam/diagnostics/asc_desc_test/grids")

PATCH_SIZE_DEFAULT = 160
STRIDE_DEFAULT = 40
LAT_MIN_DEFAULT = -70.0
LAT_MAX_DEFAULT = 70.0
MIN_TARGET_VALID_FRACTION_DEFAULT = 0.70
MAX_PERMANENT_INVALID_FRACTION_DEFAULT = 0.30

TRAIN_MONTHS = ["202101", "202107"]
VAL_MONTHS = ["202104", "202110"]

N_CH_PER_PASS = 13  # 9 S1 + 4 S2
SLOT_OFFSETS = [0, -2, -1, 1, 2]  # target-first ordering


def day_str_to_path(variant: str, month: str, day_str: str) -> Path:
    name = {"asc": "ascOnly", "desc": "descOnly", "mixed": "mixedTest"}[variant]
    return GRID_ROOT / variant / month[:4] / f"GMI_{name}_{day_str}.nc"


def list_available_days(month: str) -> List[str]:
    # all three variants are already confirmed aligned 1:1 for this diagnostic set
    pat = re.compile(r"GMI_mixedTest_(\d{8})\.nc")
    files = sorted((GRID_ROOT / "mixed" / month[:4]).glob("GMI_mixedTest_*.nc"))
    days = []
    for f in files:
        m = pat.match(f.name)
        if m and m.group(1).startswith(month):
            days.append(m.group(1))
    return sorted(days)


def load_pass_day(variant: str, month: str, day_str: str) -> Dict[str, np.ndarray]:
    """Load one calendar day's one-pass grid: stacked 13ch Tc + sunLocalTime (NaN = missing)."""
    path = day_str_to_path(variant, month, day_str)
    ds = xr.open_dataset(path)
    tc = np.concatenate([ds["S1_Tc"].values, ds["S2_Tc"].values], axis=0).astype(np.float32)
    slt = ds["S1_sunLocalTime"].values.astype(np.float32)  # S1/S2 sunLocalTime are ~equal; S1 has wider swath coverage
    lat = ds["lat"].values.astype(np.float32)
    ds.close()
    assert tc.shape[0] == N_CH_PER_PASS
    return {"tc": tc, "slt": slt, "lat": lat}


def load_mixed_tc(month: str, day_str: str) -> np.ndarray:
    path = day_str_to_path("mixed", month, day_str)
    ds = xr.open_dataset(path)
    tc = np.concatenate([ds["S1_Tc"].values, ds["S2_Tc"].values], axis=0).astype(np.float32)
    ds.close()
    return tc


def possible_stride_positions(length: int, patch_size: int, stride: int) -> List[int]:
    if length < patch_size:
        return []
    return list(range(0, length - patch_size + 1, stride))


def patch_center_lat_ok(lat_arr: np.ndarray, r: int, patch_size: int, lat_min: float, lat_max: float) -> bool:
    center_lat = float(lat_arr[r + patch_size // 2])
    return lat_min <= center_lat <= lat_max


def permanent_invalid_fraction_from_lat(lat_arr: np.ndarray, r: int, patch_size: int, lat_min: float, lat_max: float) -> float:
    lat_patch = lat_arr[r:r + patch_size]
    invalid_rows = (lat_patch < lat_min) | (lat_patch > lat_max)
    return float(np.mean(invalid_rows))


def target_valid_fraction(mixed_tc_patch: np.ndarray) -> float:
    valid_pixel = np.any(np.isfinite(mixed_tc_patch), axis=0)
    return float(np.mean(valid_pixel))


def build_slot28(tc_asc: np.ndarray, slt_asc: np.ndarray, tc_desc: np.ndarray, slt_desc: np.ndarray) -> np.ndarray:
    """Stack into the 28-channel per-slot layout. Input arrays may contain NaN (missing)."""
    return np.concatenate(
        [tc_asc, tc_desc, slt_asc[None], slt_desc[None]], axis=0
    )  # (28, H, W)


def append_sample(f: h5py.File, X: np.ndarray, Y: np.ndarray, mask: np.ndarray,
                   rc: Tuple[int, int], target_day: str, donor_day: str) -> None:
    n = f["X_gmi"].shape[0]
    f["X_gmi"].resize((n + 1, *f["X_gmi"].shape[1:]))
    f["X_gmi"][n] = X.astype(np.float32)
    f["Y"].resize((n + 1, *f["Y"].shape[1:]))
    f["Y"][n] = Y.astype(np.float32)
    f["loss_mask"].resize((n + 1, *f["loss_mask"].shape[1:]))
    f["loss_mask"][n] = mask.astype(np.uint8)
    f["patch_rc"].resize((n + 1, 2))
    f["patch_rc"][n] = np.asarray(rc, dtype=np.int32)
    f["target_day"].resize((n + 1,))
    f["target_day"][n] = target_day
    f["donor_day"].resize((n + 1,))
    f["donor_day"][n] = donor_day


def init_h5(f: h5py.File, patch: int) -> None:
    xg_shape = (5, 28, patch, patch)
    y_shape = (26, patch, patch)
    m_shape = (2, patch, patch)
    f.create_dataset("X_gmi", shape=(0, *xg_shape), maxshape=(None, *xg_shape),
                      dtype=np.float32, chunks=(1, *xg_shape), compression="lzf")
    f.create_dataset("Y", shape=(0, *y_shape), maxshape=(None, *y_shape),
                      dtype=np.float32, chunks=(1, *y_shape), compression="lzf")
    f.create_dataset("loss_mask", shape=(0, *m_shape), maxshape=(None, *m_shape),
                      dtype=np.uint8, chunks=(1, *m_shape), compression="lzf")
    f.create_dataset("patch_rc", shape=(0, 2), maxshape=(None, 2), dtype=np.int32, chunks=True, compression="lzf")
    str_dt = h5py.string_dtype(encoding="utf-8")
    f.create_dataset("target_day", shape=(0,), maxshape=(None,), dtype=str_dt, chunks=True)
    f.create_dataset("donor_day", shape=(0,), maxshape=(None,), dtype=str_dt, chunks=True)
    f.attrs["slot_offsets"] = SLOT_OFFSETS
    f.attrs["channel_layout"] = "13 asc Tc + 13 desc Tc + 1 asc sunLocalTime + 1 desc sunLocalTime"
    f.attrs["patch_size"] = patch


def process_month_block(months: List[str], output_path: Path, target_n: int,
                         patch: int, stride: int, lat_min: float, lat_max: float,
                         min_valid_frac: float, max_perm_invalid: float, seed: int) -> None:
    rng = random.Random(seed)

    # -- preload every day in this block, both passes, into memory --
    print(f"Preloading month block {months} ...")
    day_data: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}  # (pass, day_str) -> {tc, slt}
    mixed_tc: Dict[str, np.ndarray] = {}
    month_days: Dict[str, List[str]] = {}
    lat_arr = None
    for month in months:
        days = list_available_days(month)
        month_days[month] = days
        print(f"  {month}: {len(days)} days")
        for d in days:
            for p in ("asc", "desc"):
                loaded = load_pass_day(p, month, d)
                day_data[(p, d)] = {"tc": loaded["tc"], "slt": loaded["slt"]}
                if lat_arr is None:
                    lat_arr = loaded["lat"]
            mixed_tc[d] = load_mixed_tc(month, d)
    assert lat_arr is not None
    ny, nx = lat_arr.shape[0], mixed_tc[next(iter(mixed_tc))].shape[2]

    r_positions = possible_stride_positions(ny, patch, stride)
    c_positions = possible_stride_positions(nx, patch, stride)
    print(f"Candidate grid positions: {len(r_positions)} x {len(c_positions)} = {len(r_positions) * len(c_positions)} per day")

    # target days: exclude first/last 2 calendar days of each month block (need t-2..t+2)
    target_days: List[Tuple[str, str]] = []  # (month, day_str)
    for month in months:
        days = month_days[month]
        for i in range(2, len(days) - 2):
            target_days.append((month, days[i]))
    print(f"Usable target days this block: {len(target_days)}")
    rng.shuffle(target_days)

    per_day_target = math.ceil(target_n / len(target_days))
    print(f"Approx target patches per day: {per_day_target}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0

    with h5py.File(output_path, "w") as f:
        init_h5(f, patch)
        f.attrs["months"] = months
        f.attrs["target_n"] = target_n
        f.attrs["stride"] = stride
        f.attrs["lat_min"] = lat_min
        f.attrs["lat_max"] = lat_max
        f.attrs["min_target_valid_fraction"] = min_valid_frac
        f.attrs["max_permanent_invalid_fraction"] = max_perm_invalid

        for day_idx, (month, day_str) in enumerate(target_days, start=1):
            if total_written >= target_n:
                break

            days = month_days[month]
            i = days.index(day_str)
            slot_days = [days[i + off] for off in SLOT_OFFSETS]  # target-first order
            donor_day = days[i + 1] if i + 1 < len(days) else days[i - 1]

            # build the 5x28xHxW stack and per-pass loss masks for this day, once
            slot_stacks = []
            for off, sd in zip(SLOT_OFFSETS, slot_days):
                tc_a, slt_a = day_data[("asc", sd)]["tc"], day_data[("asc", sd)]["slt"]
                tc_d, slt_d = day_data[("desc", sd)]["tc"], day_data[("desc", sd)]["slt"]

                if off == 0:
                    # target slot: apply donor extra_hide before nulling to 0-sentinel
                    tgt_gap_a = np.all(np.isnan(tc_a), axis=0)
                    tgt_gap_d = np.all(np.isnan(tc_d), axis=0)
                    don_tc_a = day_data[("asc", donor_day)]["tc"]
                    don_tc_d = day_data[("desc", donor_day)]["tc"]
                    don_gap_a = np.all(np.isnan(don_tc_a), axis=0)
                    don_gap_d = np.all(np.isnan(don_tc_d), axis=0)
                    extra_hide_a = don_gap_a & ~tgt_gap_a
                    extra_hide_d = don_gap_d & ~tgt_gap_d
                    final_hidden_a = tgt_gap_a | extra_hide_a
                    final_hidden_d = tgt_gap_d | extra_hide_d

                    y_valid_a = np.any(np.isfinite(tc_a), axis=0)
                    y_valid_d = np.any(np.isfinite(tc_d), axis=0)
                    loss_mask_a = y_valid_a & final_hidden_a
                    loss_mask_d = y_valid_d & final_hidden_d

                    y_a_full, y_d_full = np.nan_to_num(tc_a, nan=0.0), np.nan_to_num(tc_d, nan=0.0)

                    tc_a_in = np.where(final_hidden_a[None], np.nan, tc_a)
                    tc_d_in = np.where(final_hidden_d[None], np.nan, tc_d)
                    slt_a_in = np.where(final_hidden_a, np.nan, slt_a)
                    slt_d_in = np.where(final_hidden_d, np.nan, slt_d)
                else:
                    tc_a_in, tc_d_in, slt_a_in, slt_d_in = tc_a, tc_d, slt_a, slt_d

                slot = build_slot28(
                    np.nan_to_num(tc_a_in, nan=0.0), np.nan_to_num(slt_a_in, nan=0.0),
                    np.nan_to_num(tc_d_in, nan=0.0), np.nan_to_num(slt_d_in, nan=0.0),
                )
                slot_stacks.append(slot)

            X_full = np.stack(slot_stacks, axis=0)  # (5, 28, H, W)
            Y_full = np.stack([y_a_full, y_d_full], axis=0).reshape(26, ny, nx)
            mask_full = np.stack([loss_mask_a, loss_mask_d], axis=0)  # (2, H, W) bool
            mixed_full = mixed_tc[day_str]

            candidate_coords = [(r, c) for r in r_positions for c in c_positions]
            rng.shuffle(candidate_coords)

            remaining_global = target_n - total_written
            target_here = min(per_day_target, remaining_global)
            accepted_here = 0

            for (r, c) in candidate_coords:
                if accepted_here >= target_here:
                    break

                if not patch_center_lat_ok(lat_arr, r, patch, lat_min, lat_max):
                    continue
                if permanent_invalid_fraction_from_lat(lat_arr, r, patch, lat_min, lat_max) > max_perm_invalid:
                    continue

                mixed_patch = mixed_full[:, r:r + patch, c:c + patch]
                if target_valid_fraction(mixed_patch) < min_valid_frac:
                    continue

                X_patch = X_full[:, :, r:r + patch, c:c + patch]
                Y_patch = Y_full[:, r:r + patch, c:c + patch]
                mask_patch = mask_full[:, r:r + patch, c:c + patch]

                append_sample(f, X_patch, Y_patch, mask_patch, (r, c), day_str, donor_day)
                accepted_here += 1
                total_written += 1

                if total_written % 1000 == 0:
                    print(f"  total written: {total_written}/{target_n}")

                if total_written >= target_n:
                    break

            print(f"[{day_idx}/{len(target_days)}] day {day_str}: accepted {accepted_here} (total {total_written}/{target_n})")

        f.attrs["num_patches_actual"] = total_written

    print(f"Saved {output_path} -- {total_written} patches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--target-n", type=int, default=15000)
    ap.add_argument("--patch-size", type=int, default=PATCH_SIZE_DEFAULT)
    ap.add_argument("--stride", type=int, default=STRIDE_DEFAULT)
    ap.add_argument("--lat-min", type=float, default=LAT_MIN_DEFAULT)
    ap.add_argument("--lat-max", type=float, default=LAT_MAX_DEFAULT)
    ap.add_argument("--min-target-valid-fraction", type=float, default=MIN_TARGET_VALID_FRACTION_DEFAULT)
    ap.add_argument("--max-permanent-invalid-fraction", type=float, default=MAX_PERMANENT_INVALID_FRACTION_DEFAULT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    months = TRAIN_MONTHS if args.split == "train" else VAL_MONTHS
    process_month_block(
        months=months, output_path=args.output, target_n=args.target_n,
        patch=args.patch_size, stride=args.stride, lat_min=args.lat_min, lat_max=args.lat_max,
        min_valid_frac=args.min_target_valid_fraction, max_perm_invalid=args.max_permanent_invalid_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
