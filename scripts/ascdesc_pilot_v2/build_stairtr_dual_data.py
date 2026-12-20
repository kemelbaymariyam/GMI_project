#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the dual-output STAIRTr dataset: input = asc+desc (26ch) x 5 slots,
output = asc+desc (26ch) for the target day -- reconstructing BOTH passes
separately, not collapsing to one mixed target.

Target-slot masking uses "Approach B" (confirmed via explore_masking_v2.py):
one shared hidden region, sized/shaped like the MIXED case's own donor-overlay
mask, applied separately to the asc-half and desc-half of the target slot --
NOT each pass computing its own (much sparser) donor pattern. A pixel only
shows a real asc (or desc) value if that pass genuinely observed it there.

Reference slots (t-2,t-1,t+1,t+2) keep ONLY their natural real gaps, same as
every other variant built so far -- no additional masking there.

Output schema:
  X_gmi [N, 130, 160, 160] float32   -- 5 slots x 26ch (13 asc + 13 desc)
  Y     [N, 26, 160, 160] float32    -- target day's asc truth (13) + desc truth (13)
  col0, row0, day_A                  -- same as before
  gap_mask_input [N, 5, 2, 160, 160] uint8  -- per slot, per pass: natural obs bitmap (diagnostic)
  loss_mask      [N, 2, 160, 160] uint8     -- [0]=asc checkable, [1]=desc checkable
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import xarray as xr

DIAG_ROOT = Path("/lustre/home/mariyam/diagnostics/asc_desc_test")
GRID_ROOTS = {"mixed": DIAG_ROOT / "grids" / "mixed", "asc": DIAG_ROOT / "grids" / "asc", "desc": DIAG_ROOT / "grids" / "desc"}
FILE_PREFIX = {"mixed": "GMI_mixedTest", "asc": "GMI_ascOnly", "desc": "GMI_descOnly"}

OUT_DIR = DIAG_ROOT / "stairtr_pilot" / "data_dual"
NORM_STATS_PATH = DIAG_ROOT / "stairtr_pilot" / "data" / "norm_stats_pilot.json"  # reuse existing stats

TEST_MONTHS = ["2021-01", "2021-04", "2021-07", "2021-10"]
PATCH_SIZE = 160
NY, NX = 1440, 2880
COVERAGE_MIN_FRAC = 0.05  # based on CHECKABLE (post-mask) coverage, either pass
SEED = 42
VAL_FRACTION = 0.15
DONOR_OFFSETS = [-1, 1]

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS


def day_path(version: str, day: pd.Timestamp) -> Path:
    return GRID_ROOTS[version] / f"{day.year}" / f"{FILE_PREFIX[version]}_{day:%Y%m%d}.nc"


def days_in_month(year_month: str) -> List[pd.Timestamp]:
    start = pd.Timestamp(year_month + "-01")
    end = start + pd.offsets.MonthEnd(0)
    return list(pd.date_range(start, end, freq="D"))


def load_day_13ch(version: str, day: pd.Timestamp) -> np.ndarray:
    ds = xr.open_dataset(day_path(version, day))
    s1 = ds["S1_Tc"].sel(channel_S1=S1_CHANNELS).values.astype(np.float32)
    s2 = ds["S2_Tc"].sel(channel_S2=S2_CHANNELS).values.astype(np.float32)
    ds.close()
    return np.concatenate([s1, s2], axis=0)


def valid_target_days() -> Dict[str, List[pd.Timestamp]]:
    out = {}
    for ym in TEST_MONTHS:
        days = days_in_month(ym)
        out[ym] = days[2:-2]
    return out


def train_val_split_days(target_days: Dict[str, List[pd.Timestamp]]) -> Tuple[List[pd.Timestamp], List[pd.Timestamp]]:
    rng = np.random.default_rng(SEED)
    train, val = [], []
    for ym, days in target_days.items():
        days = list(days)
        rng.shuffle(days)
        n_val = max(1, int(round(len(days) * VAL_FRACTION)))
        val.extend(days[:n_val])
        train.extend(days[n_val:])
    train.sort(); val.sort()
    return train, val


def row_blocks_with_data(sample_day: pd.Timestamp) -> List[int]:
    y = load_day_13ch("mixed", sample_day)
    valid_any = np.any(np.isfinite(y), axis=0)
    row_has_data = valid_any.any(axis=1)
    return [r for r in range(0, NY - PATCH_SIZE + 1, PATCH_SIZE) if row_has_data[r:r + PATCH_SIZE].any()]


def col_blocks() -> List[int]:
    return list(range(0, NX - PATCH_SIZE + 1, PATCH_SIZE))


def apply_zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    shape = [1] * x.ndim
    shape[-3] = 13
    return (x - mean.reshape(shape)) / std.reshape(shape)


def apply_percentile_scale(y: np.ndarray, p1: np.ndarray, p99: np.ndarray) -> np.ndarray:
    shape = [1] * y.ndim
    shape[-3] = 13
    p1r = p1.reshape(shape); p99r = p99.reshape(shape)
    scaled = (y - p1r) / np.clip(p99r - p1r, 1e-6, None) * 2.0 - 1.0
    return np.clip(scaled, -1.0, 1.0)


class IncrementalH5Writer:
    def __init__(self, out_h5: Path, out_masks_h5: Path, flush_every: int = 200):
        self.f = h5py.File(out_h5, "w")
        self.fm = h5py.File(out_masks_h5, "w")
        self.flush_every = flush_every
        self.buf = {k: [] for k in ["X", "Y", "col0", "row0", "day", "gap", "loss"]}
        self.n_written = 0

        self.ds_X = self.f.create_dataset("X_gmi", shape=(0, 130, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 130, PATCH_SIZE, PATCH_SIZE),
                                           dtype=np.float32, chunks=(1, 130, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4)
        self.ds_Y = self.f.create_dataset("Y", shape=(0, 26, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 26, PATCH_SIZE, PATCH_SIZE),
                                           dtype=np.float32, chunks=(1, 26, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4)
        self.ds_col0 = self.f.create_dataset("col0", shape=(0,), maxshape=(None,), dtype=np.int32)
        self.ds_row0 = self.f.create_dataset("row0", shape=(0,), maxshape=(None,), dtype=np.int32)
        self.ds_day = self.f.create_dataset("day_A", shape=(0,), maxshape=(None,), dtype="S10")
        self.ds_gap = self.fm.create_dataset("gap_mask_input", shape=(0, 5, 2, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 5, 2, PATCH_SIZE, PATCH_SIZE),
                                              dtype=np.uint8, chunks=(1, 5, 2, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4)
        self.ds_loss = self.fm.create_dataset("loss_mask", shape=(0, 2, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 2, PATCH_SIZE, PATCH_SIZE),
                                               dtype=np.uint8, chunks=(1, 2, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4)

    def add(self, x, y, col0, row0, day_str, gap, loss):
        self.buf["X"].append(x); self.buf["Y"].append(y)
        self.buf["col0"].append(col0); self.buf["row0"].append(row0)
        self.buf["day"].append(day_str); self.buf["gap"].append(gap); self.buf["loss"].append(loss)
        if len(self.buf["X"]) >= self.flush_every:
            self._flush()

    def _flush(self):
        if not self.buf["X"]:
            return
        k = len(self.buf["X"]); s = self.n_written; e = s + k
        for ds in (self.ds_X, self.ds_Y, self.ds_col0, self.ds_row0, self.ds_day, self.ds_gap, self.ds_loss):
            ds.resize(e, axis=0)
        self.ds_X[s:e] = np.stack(self.buf["X"])
        self.ds_Y[s:e] = np.stack(self.buf["Y"])
        self.ds_col0[s:e] = np.array(self.buf["col0"], dtype=np.int32)
        self.ds_row0[s:e] = np.array(self.buf["row0"], dtype=np.int32)
        self.ds_day[s:e] = np.array(self.buf["day"], dtype="S10")
        self.ds_gap[s:e] = np.stack(self.buf["gap"])
        self.ds_loss[s:e] = np.stack(self.buf["loss"])
        self.n_written = e
        self.buf = {k: [] for k in self.buf}

    def close(self):
        self._flush()
        self.f.attrs["variant"] = "ascdesc_dual"
        self.f.attrs["masking"] = "approach_B_shared_mixed_mask"
        self.f.close(); self.fm.close()
        return self.n_written


def build_dataset(days: List[pd.Timestamp], mean, std, p1, p99, row_starts, col_starts, out_h5, out_masks_h5) -> int:
    writer = IncrementalH5Writer(out_h5, out_masks_h5)
    offsets = [0, -2, -1, 1, 2]
    donor_rng = np.random.default_rng(SEED)

    by_month: Dict[str, List[pd.Timestamp]] = {}
    for d in days:
        by_month.setdefault(f"{d.year}-{d.month:02d}", []).append(d)

    for ym, mdays in by_month.items():
        needed_days = sorted(set(d + pd.Timedelta(days=off) for d in mdays for off in offsets)
                              | set(d + pd.Timedelta(days=don) for d in mdays for don in DONOR_OFFSETS))
        cache: Dict[pd.Timestamp, Dict[str, np.ndarray]] = {}
        for d in needed_days:
            cache[d] = {"mixed": load_day_13ch("mixed", d), "asc": load_day_13ch("asc", d), "desc": load_day_13ch("desc", d)}

        for target_day in mdays:
            mixed_t = cache[target_day]["mixed"]
            asc_t = cache[target_day]["asc"]
            desc_t = cache[target_day]["desc"]

            nat_valid_mixed = np.any(np.isfinite(mixed_t), axis=0)
            nat_valid_asc = np.any(np.isfinite(asc_t), axis=0)
            nat_valid_desc = np.any(np.isfinite(desc_t), axis=0)

            donor_offset = int(donor_rng.choice(DONOR_OFFSETS))
            donor_day = target_day + pd.Timedelta(days=donor_offset)
            donor_gap_mixed = ~np.any(np.isfinite(cache[donor_day]["mixed"]), axis=0)

            hidden_shared = (~nat_valid_mixed) | donor_gap_mixed
            hidden_asc = hidden_shared | (~nat_valid_asc)
            hidden_desc = hidden_shared | (~nat_valid_desc)

            # reference slots (1-4): natural gaps only, no extra masking
            slot_grids = []
            for off in offsets[1:]:
                d = target_day + pd.Timedelta(days=off)
                slot_grids.append(np.concatenate([cache[d]["asc"], cache[d]["desc"]], axis=0))

            asc_z_t = np.nan_to_num(apply_zscore(asc_t, mean, std), nan=0.0)
            desc_z_t = np.nan_to_num(apply_zscore(desc_t, mean, std), nan=0.0)

            for r in row_starts:
                for c in col_starts:
                    sl = (slice(None), slice(r, r + PATCH_SIZE), slice(c, c + PATCH_SIZE))
                    sl2 = (slice(r, r + PATCH_SIZE), slice(c, c + PATCH_SIZE))

                    h_asc = hidden_asc[sl2]; h_desc = hidden_desc[sl2]
                    asc_valid_p = nat_valid_asc[sl2]; desc_valid_p = nat_valid_desc[sl2]

                    loss_asc = (asc_valid_p & h_asc)
                    loss_desc = (desc_valid_p & h_desc)
                    if (loss_asc | loss_desc).mean() < COVERAGE_MIN_FRAC:
                        continue

                    # ---- slot 0: target, Approach B masking ----
                    asc_in = asc_z_t[sl].copy(); asc_in[:, h_asc] = 0.0
                    desc_in = desc_z_t[sl].copy(); desc_in[:, h_desc] = 0.0
                    slot0 = np.concatenate([asc_in, desc_in], axis=0)

                    # ---- slots 1-4: reference days, natural gaps only ----
                    x_slots = [slot0]
                    gap_mask = np.zeros((5, 2, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
                    gap_mask[0, 0] = asc_valid_p.astype(np.uint8)
                    gap_mask[0, 1] = desc_valid_p.astype(np.uint8)
                    for si, sg in enumerate(slot_grids, start=1):
                        sp = sg[sl]  # [26,P,P]
                        gap_mask[si, 0] = np.any(np.isfinite(sp[:13]), axis=0).astype(np.uint8)
                        gap_mask[si, 1] = np.any(np.isfinite(sp[13:]), axis=0).astype(np.uint8)
                        sp_asc_z = apply_zscore(sp[:13], mean, std)
                        sp_desc_z = apply_zscore(sp[13:], mean, std)
                        sp_z = np.nan_to_num(np.concatenate([sp_asc_z, sp_desc_z], axis=0), nan=0.0)
                        x_slots.append(sp_z.astype(np.float32))

                    x_patch = np.concatenate(x_slots, axis=0).astype(np.float32)  # [130,P,P]

                    y_asc = apply_percentile_scale(asc_t[sl], p1, p99)
                    y_desc = apply_percentile_scale(desc_t[sl], p1, p99)
                    y_patch = np.nan_to_num(np.concatenate([y_asc, y_desc], axis=0), nan=0.0).astype(np.float32)

                    loss_mask = np.stack([loss_asc, loss_desc], axis=0).astype(np.uint8)  # [2,P,P]

                    writer.add(x_patch, y_patch, c, r, str(target_day.date()), gap_mask, loss_mask)

        cache.clear()

    n = writer.close()
    if n == 0:
        raise RuntimeError("No patches extracted")
    return n


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads(NORM_STATS_PATH.read_text())
    mean = np.array(stats["x_mean"], dtype=np.float32)
    std = np.array(stats["x_std"], dtype=np.float32)
    p1 = np.array(stats["y_p1"], dtype=np.float32)
    p99 = np.array(stats["y_p99"], dtype=np.float32)
    print(f"reusing norm stats from {NORM_STATS_PATH}")

    target_days = valid_target_days()
    train_days, val_days = train_val_split_days(target_days)
    print(f"Train days: {len(train_days)}, Val days: {len(val_days)}")

    row_starts = row_blocks_with_data(train_days[0])
    col_starts = col_blocks()
    print(f"Block grid: {len(row_starts)} row-blocks x {len(col_starts)} col-blocks")

    for split_name, split_days in [("train", train_days), ("val", val_days)]:
        out_h5 = OUT_DIR / f"{split_name}_ascdesc_dual.h5"
        out_masks_h5 = OUT_DIR / f"{split_name}_ascdesc_dual_masks.h5"
        print(f"\nBuilding {split_name} ...")
        n = build_dataset(split_days, mean, std, p1, p99, row_starts, col_starts, out_h5, out_masks_h5)
        print(f"  wrote {n} patches -> {out_h5.name}, {out_masks_h5.name}")


if __name__ == "__main__":
    main()
