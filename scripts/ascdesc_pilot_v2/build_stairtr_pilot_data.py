#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build STAIRTr pilot training/validation H5 datasets from the asc/desc
diagnostic grids (Step 1 of the asc_desc_test diagnostic), in the same H5
schema as the original (lost) train_inpaint_tk2_70k.h5:

  X_gmi [N, 65 or 130, 160, 160] float32   -- 5 temporal slots, index 0=target
                                                (donor-overlay masked, see below), 1-4=t-2,t-1,t+1,t+2
  Y     [N, 13, 160, 160] float32          -- target day's TRUE mixed grid
  col0, row0 [N] int32                     -- patch origin in the 1440x2880 grid
  day_A [N] str                            -- target day, 'YYYY-MM-DD'

  gap_mask_input [N, 5, 160, 160] uint8    -- 1 = observed that slot/pixel
  loss_mask      [N, 1, 160, 160] uint8    -- 1 = score this target pixel

Two dataset variants, same Y and same patch locations/days (so they're
directly comparable):
  - "mixed":   each of the 5 slots = MIXED grid, 13 channels  -> X_gmi has 65 ch
  - "ascdesc": each of the 5 slots = [ASC 13ch, DESC 13ch]    -> X_gmi has 130 ch

Y is always the mixed grid's target day (the real/current ground truth) in
BOTH variants -- this tests "does richer asc/desc input help reconstruct the
same target", not two separate asc-world/desc-world models (confirmed with
the user).

Normalization:
  - inputs: per-channel z-score, stats computed from TRAIN days' MIXED grid
    valid pixels only (same 13 stats reused for both the asc-half and the
    desc-half of the ascdesc variant -- same physical channels/units).
  - target: per-channel scaled to ~[-1,1] via train-day 1st/99th percentile
    (the original's exact formula is lost; this is a standard, documented
    substitute consistent with the model's Tanh output head).

Train/val split: day-level (not patch-level, to avoid leakage), 85/15,
stratified per test month, seed=42.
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
GRID_ROOTS = {
    "mixed": DIAG_ROOT / "grids" / "mixed",
    "asc": DIAG_ROOT / "grids" / "asc",
    "desc": DIAG_ROOT / "grids" / "desc",
}
FILE_PREFIX = {"mixed": "GMI_mixedTest", "asc": "GMI_ascOnly", "desc": "GMI_descOnly"}

OUT_DIR = DIAG_ROOT / "stairtr_pilot" / "data"

TEST_MONTHS = ["2021-01", "2021-04", "2021-07", "2021-10"]
PATCH_SIZE = 160
NY, NX = 1440, 2880
COVERAGE_MIN_FRAC = 0.05  # min fraction of target-day pixels that must be real
SEED = 42
VAL_FRACTION = 0.15

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS  # 13, fixed order used everywhere


def day_path(version: str, day: pd.Timestamp) -> Path:
    return GRID_ROOTS[version] / f"{day.year}" / f"{FILE_PREFIX[version]}_{day:%Y%m%d}.nc"


def days_in_month(year_month: str) -> List[pd.Timestamp]:
    start = pd.Timestamp(year_month + "-01")
    end = start + pd.offsets.MonthEnd(0)
    return list(pd.date_range(start, end, freq="D"))


def load_day_13ch(version: str, day: pd.Timestamp) -> np.ndarray:
    """Returns [13, NY, NX] float32, NaN where not observed, fixed channel order."""
    p = day_path(version, day)
    ds = xr.open_dataset(p)
    s1 = ds["S1_Tc"].sel(channel_S1=S1_CHANNELS).values.astype(np.float32)   # [9,NY,NX]
    s2 = ds["S2_Tc"].sel(channel_S2=S2_CHANNELS).values.astype(np.float32)   # [4,NY,NX]
    ds.close()
    return np.concatenate([s1, s2], axis=0)  # [13,NY,NX]


def valid_target_days() -> Dict[str, List[pd.Timestamp]]:
    """target days per month that have a full t-2..t+2 window inside that month."""
    out = {}
    for ym in TEST_MONTHS:
        days = days_in_month(ym)
        out[ym] = days[2:-2]  # need 2 before, 2 after, within the same month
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
    train.sort()
    val.sort()
    return train, val


def row_blocks_with_data(sample_day: pd.Timestamp) -> List[int]:
    """Row-block starts (step=PATCH_SIZE) that intersect the sensor's valid
    latitude band, determined empirically from one real day's mixed grid
    rather than hardcoding lat thresholds."""
    y = load_day_13ch("mixed", sample_day)
    valid_any = np.any(np.isfinite(y), axis=0)  # [NY,NX]
    row_has_data = valid_any.any(axis=1)        # [NY]
    starts = []
    for r in range(0, NY - PATCH_SIZE + 1, PATCH_SIZE):
        if row_has_data[r:r + PATCH_SIZE].any():
            starts.append(r)
    return starts


def col_blocks() -> List[int]:
    return list(range(0, NX - PATCH_SIZE + 1, PATCH_SIZE))


# ============================================================
# Normalization stats (train days only, MIXED grid)
# ============================================================
def compute_norm_stats(train_days: List[pd.Timestamp]) -> Dict[str, List[float]]:
    sums = np.zeros(13, dtype=np.float64)
    sumsq = np.zeros(13, dtype=np.float64)
    counts = np.zeros(13, dtype=np.float64)
    percentile_samples = [[] for _ in range(13)]

    rng = np.random.default_rng(SEED)

    for day in train_days:
        y = load_day_13ch("mixed", day)  # [13,NY,NX]
        for c in range(13):
            vals = y[c][np.isfinite(y[c])]
            if vals.size == 0:
                continue
            sums[c] += vals.sum()
            sumsq[c] += (vals.astype(np.float64) ** 2).sum()
            counts[c] += vals.size
            # subsample for percentile estimate (memory)
            if vals.size > 20000:
                idx = rng.choice(vals.size, 20000, replace=False)
                vals = vals[idx]
            percentile_samples[c].append(vals)

    mean = sums / counts
    var = sumsq / counts - mean ** 2
    std = np.sqrt(np.clip(var, 1e-6, None))

    p1 = np.zeros(13)
    p99 = np.zeros(13)
    for c in range(13):
        allvals = np.concatenate(percentile_samples[c])
        p1[c] = np.percentile(allvals, 1)
        p99[c] = np.percentile(allvals, 99)

    return {
        "channels": ALL_CHANNELS,
        "x_mean": mean.tolist(),
        "x_std": std.tolist(),
        "y_p1": p1.tolist(),
        "y_p99": p99.tolist(),
        "note": "x_mean/x_std: per-channel z-score stats from TRAIN days' mixed grid, "
                "valid pixels only; reused identically for the asc-half and desc-half "
                "of the ascdesc variant. y_p1/y_p99: per-channel 1st/99th percentile, "
                "used to scale the target to ~[-1,1] for the model's Tanh head.",
    }


def apply_zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    # x: [...,13,H,W] or [13,H,W]; mean/std: [13]
    shape = [1] * x.ndim
    shape[-3] = 13
    return (x - mean.reshape(shape)) / std.reshape(shape)


def apply_percentile_scale(y: np.ndarray, p1: np.ndarray, p99: np.ndarray) -> np.ndarray:
    shape = [1] * y.ndim
    shape[-3] = 13
    p1r = p1.reshape(shape)
    p99r = p99.reshape(shape)
    scaled = (y - p1r) / np.clip(p99r - p1r, 1e-6, None) * 2.0 - 1.0
    return np.clip(scaled, -1.0, 1.0)


# ============================================================
# Patch extraction
# ============================================================
class IncrementalH5Writer:
    """Appends patches straight to resizable HDF5 datasets so we never hold
    more than one patch (plus a small write buffer) in RAM -- at up to 130
    channels x 160 x 160 float32 per patch, accumulating thousands of these
    in Python lists before a final np.stack would use tens of GB of RAM."""

    def __init__(self, out_h5: Path, out_masks_h5: Path, n_ch: int, flush_every: int = 200):
        self.f = h5py.File(out_h5, "w")
        self.fm = h5py.File(out_masks_h5, "w")
        self.n_ch = n_ch
        self.flush_every = flush_every
        self.buf_X, self.buf_Y, self.buf_col0, self.buf_row0, self.buf_day = [], [], [], [], []
        self.buf_gap, self.buf_loss = [], []
        self.n_written = 0

        self.ds_X = self.f.create_dataset(
            "X_gmi", shape=(0, n_ch, PATCH_SIZE, PATCH_SIZE), maxshape=(None, n_ch, PATCH_SIZE, PATCH_SIZE),
            dtype=np.float32, chunks=(1, n_ch, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4,
        )
        self.ds_Y = self.f.create_dataset(
            "Y", shape=(0, 13, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 13, PATCH_SIZE, PATCH_SIZE),
            dtype=np.float32, chunks=(1, 13, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4,
        )
        self.ds_col0 = self.f.create_dataset("col0", shape=(0,), maxshape=(None,), dtype=np.int32)
        self.ds_row0 = self.f.create_dataset("row0", shape=(0,), maxshape=(None,), dtype=np.int32)
        self.ds_day = self.f.create_dataset("day_A", shape=(0,), maxshape=(None,), dtype="S10")

        self.ds_gap = self.fm.create_dataset(
            "gap_mask_input", shape=(0, 5, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 5, PATCH_SIZE, PATCH_SIZE),
            dtype=np.uint8, chunks=(1, 5, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4,
        )
        self.ds_loss = self.fm.create_dataset(
            "loss_mask", shape=(0, 1, PATCH_SIZE, PATCH_SIZE), maxshape=(None, 1, PATCH_SIZE, PATCH_SIZE),
            dtype=np.uint8, chunks=(1, 1, PATCH_SIZE, PATCH_SIZE), compression="gzip", compression_opts=4,
        )

    def add(self, x_patch, y_scaled, col0, row0, day_str, gap_mask, loss_mask):
        self.buf_X.append(x_patch)
        self.buf_Y.append(y_scaled)
        self.buf_col0.append(col0)
        self.buf_row0.append(row0)
        self.buf_day.append(day_str)
        self.buf_gap.append(gap_mask)
        self.buf_loss.append(loss_mask)
        if len(self.buf_X) >= self.flush_every:
            self._flush()

    def _flush(self):
        if not self.buf_X:
            return
        k = len(self.buf_X)
        s = self.n_written
        e = s + k
        for ds in (self.ds_X, self.ds_Y, self.ds_col0, self.ds_row0, self.ds_day, self.ds_gap, self.ds_loss):
            ds.resize(e, axis=0)
        self.ds_X[s:e] = np.stack(self.buf_X)
        self.ds_Y[s:e] = np.stack(self.buf_Y)
        self.ds_col0[s:e] = np.array(self.buf_col0, dtype=np.int32)
        self.ds_row0[s:e] = np.array(self.buf_row0, dtype=np.int32)
        self.ds_day[s:e] = np.array(self.buf_day, dtype="S10")
        self.ds_gap[s:e] = np.stack(self.buf_gap)
        self.ds_loss[s:e] = np.stack(self.buf_loss)
        self.n_written = e
        self.buf_X, self.buf_Y, self.buf_col0, self.buf_row0, self.buf_day = [], [], [], [], []
        self.buf_gap, self.buf_loss = [], []

    def close(self, variant: str, coverage_min_frac: float):
        self._flush()
        self.f.attrs["variant"] = variant
        self.f.attrs["n_channels_per_slot"] = self.n_ch // 5
        self.f.attrs["coverage_min_frac"] = coverage_min_frac
        self.f.close()
        self.fm.close()
        return self.n_written


def build_dataset(
    days: List[pd.Timestamp],
    variant: str,  # "mixed" or "ascdesc"
    stats: Dict[str, List[float]],
    row_starts: List[int],
    col_starts: List[int],
    out_h5: Path,
    out_masks_h5: Path,
) -> int:
    mean = np.array(stats["x_mean"], dtype=np.float32)
    std = np.array(stats["x_std"], dtype=np.float32)
    p1 = np.array(stats["y_p1"], dtype=np.float32)
    p99 = np.array(stats["y_p99"], dtype=np.float32)

    n_ch_per_slot = 13 if variant == "mixed" else 26
    writer = IncrementalH5Writer(out_h5, out_masks_h5, n_ch=5 * n_ch_per_slot)

    # index 0 MUST be the target day -- gmi.model.STAIRTr.forward() always reads
    # its output from tok[:, 0] ("index 0 = target day (masked/dummy-filled)",
    # model.py line 641), regardless of what calendar day we put there. Indices
    # 1-4 are the four real reference days, in the order the model docstring
    # itself lists them (t-2, t-1, t+1, t+2).
    offsets = [0, -2, -1, 1, 2]

    # Donor-overlay masking (per the recovered supervision protocol): the
    # target slot is NOT fully blanked. A real missing-pixel pattern is
    # borrowed from a donor day (+-1 day) and overlaid on top of the target
    # day's own real gaps -- the model keeps seeing its own real values
    # everywhere except the borrowed patch, and is scored ONLY on pixels that
    # (a) truly have a known value (Y finite) and (b) were hidden by the
    # donor overlay. This matches the documented +-1-day donor convention
    # and is what the real STAIR-Tr v1 baseline (7.053K pooled RMSE) used --
    # full blanking (an earlier attempt here) is a different, much harder,
    # non-standard task and is NOT what that number reflects.
    donor_rng = np.random.default_rng(SEED)

    by_month: Dict[str, List[pd.Timestamp]] = {}
    for d in days:
        by_month.setdefault(f"{d.year}-{d.month:02d}", []).append(d)

    for ym, mdays in by_month.items():
        # cache this month's needed day grids to avoid re-reading per patch.
        # "mixed" is always cached (needed for Y AND for the donor gap
        # pattern, regardless of variant); asc/desc additionally for ascdesc.
        needed_days = sorted(set(
            d + pd.Timedelta(days=off) for d in mdays for off in offsets
        ))
        cache: Dict[pd.Timestamp, Dict[str, np.ndarray]] = {}
        for d in needed_days:
            entry = {"mixed": load_day_13ch("mixed", d)}
            if variant == "ascdesc":
                entry["asc"] = load_day_13ch("asc", d)
                entry["desc"] = load_day_13ch("desc", d)
            cache[d] = entry

        for target_day in mdays:
            y_full = cache[target_day]["mixed"]

            slot_grids = []  # list of [n_ch_per_slot, NY, NX], one per temporal slot
            for off in offsets:
                d = target_day + pd.Timedelta(days=off)
                if variant == "mixed":
                    slot_grids.append(cache[d]["mixed"])
                else:
                    slot_grids.append(np.concatenate([cache[d]["asc"], cache[d]["desc"]], axis=0))

            donor_offset = int(donor_rng.choice([-1, 1]))
            donor_day = target_day + pd.Timedelta(days=donor_offset)
            donor_mixed = cache[donor_day]["mixed"]  # already cached (offsets include -1 and +1)
            donor_gap_full = ~np.any(np.isfinite(donor_mixed), axis=0)  # [NY,NX], True=donor had no data here

            for r in row_starts:
                for c in col_starts:
                    y_patch = y_full[:, r:r + PATCH_SIZE, c:c + PATCH_SIZE]
                    valid_any = np.any(np.isfinite(y_patch), axis=0)
                    cov = valid_any.mean()
                    if cov < COVERAGE_MIN_FRAC:
                        continue

                    donor_gap_patch = donor_gap_full[r:r + PATCH_SIZE, c:c + PATCH_SIZE]

                    x_slots = []
                    gap_mask = np.zeros((5, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
                    for si, sg in enumerate(slot_grids):
                        sp = sg[:, r:r + PATCH_SIZE, c:c + PATCH_SIZE]  # [n_ch_per_slot,P,P]
                        slot_valid_any = np.any(np.isfinite(sp), axis=0)
                        # gap_mask always records the REAL observation pattern for
                        # every slot (diagnostic only, never fed to the model).
                        gap_mask[si] = slot_valid_any.astype(np.uint8)

                        if variant == "mixed":
                            sp_z = apply_zscore(sp, mean, std)
                        else:
                            sp_asc = apply_zscore(sp[:13], mean, std)
                            sp_desc = apply_zscore(sp[13:], mean, std)
                            sp_z = np.concatenate([sp_asc, sp_desc], axis=0)
                        sp_z = np.nan_to_num(sp_z, nan=0.0)

                        if si == 0:
                            # Slot 0 = target day. Hide pixels that are either
                            # naturally missing that day OR covered by the
                            # borrowed donor-gap overlay -- everywhere else,
                            # the target day's own real (z-scored) values stay
                            # visible, matching the real supervision protocol.
                            hidden_for_input = (~slot_valid_any) | donor_gap_patch
                            sp_z[:, hidden_for_input] = 0.0

                        x_slots.append(sp_z.astype(np.float32))

                    x_patch = np.concatenate(x_slots, axis=0)  # [5*n_ch_per_slot, P, P]

                    y_scaled = apply_percentile_scale(y_patch, p1, p99)
                    y_scaled = np.nan_to_num(y_scaled, nan=0.0).astype(np.float32)
                    # Score ONLY pixels that are truly known (Y finite) AND were
                    # hidden by the donor overlay -- genuinely checkable ground
                    # truth, never a trivial copy-through of visible input.
                    loss_mask = (valid_any & donor_gap_patch).astype(np.uint8)[None, ...]  # [1,P,P]

                    writer.add(x_patch, y_scaled, c, r, str(target_day.date()), gap_mask, loss_mask)

        cache.clear()

    n = writer.close(variant, COVERAGE_MIN_FRAC)
    if n == 0:
        raise RuntimeError(f"No patches extracted for variant={variant}")
    return n


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    target_days = valid_target_days()
    total_targets = sum(len(v) for v in target_days.values())
    print(f"Valid target days (full t-2..t+2 window, same month): {total_targets}")
    for ym, days in target_days.items():
        print(f"  {ym}: {len(days)} days ({days[0].date()} .. {days[-1].date()})")

    train_days, val_days = train_val_split_days(target_days)
    print(f"Train days: {len(train_days)}, Val days: {len(val_days)}")

    row_starts = row_blocks_with_data(train_days[0])
    col_starts = col_blocks()
    print(f"Block grid: {len(row_starts)} row-blocks x {len(col_starts)} col-blocks "
          f"= {len(row_starts) * len(col_starts)} candidate patches/day")

    print("Computing normalization stats from train days (mixed grid)...")
    stats = compute_norm_stats(train_days)
    stats_path = OUT_DIR / "norm_stats_pilot.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"Saved {stats_path}")
    print("x_mean:", [round(v, 2) for v in stats["x_mean"]])
    print("x_std: ", [round(v, 2) for v in stats["x_std"]])
    print("y_p1:  ", [round(v, 2) for v in stats["y_p1"]])
    print("y_p99: ", [round(v, 2) for v in stats["y_p99"]])

    for variant in ["mixed", "ascdesc"]:
        for split_name, split_days in [("train", train_days), ("val", val_days)]:
            out_h5 = OUT_DIR / f"{split_name}_{variant}.h5"
            out_masks_h5 = OUT_DIR / f"{split_name}_{variant}_masks.h5"
            print(f"\nBuilding {variant}/{split_name} ...")
            n = build_dataset(split_days, variant, stats, row_starts, col_starts, out_h5, out_masks_h5)
            print(f"  wrote {n} patches -> {out_h5.name}, {out_masks_h5.name}")


if __name__ == "__main__":
    main()
