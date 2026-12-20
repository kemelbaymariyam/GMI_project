#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Config 2 (t±2, conv) with a ConvNeXtV2-UNet instead of the plain UNet
baseline (checkpoints_inpaint_config2, val RMSE 7.53K @ epoch 21). Same
data (train_inpaint_tk2_70k.h5 / val_inpaint_tk2_9k.h5, reused unchanged),
same normalization stats, and the same documented optimizer/schedule
hyperparameters as the historical run (Adam lr=1e-3, ReduceLROnPlateau
patience=5/factor=0.5/min_lr=1e-6, batch=48, early-stop patience=15,
seed=42) -- only the model architecture differs, for a controlled
comparison.

Data loading streams directly from the H5 files per batch (parallel-read,
not preloaded) -- a full in-memory preload (what the smaller 130GB dual-
STAIRTr dataset used successfully) hit this cluster's per-user memory
cgroup limit on this dataset (~800GB uncompressed) and was OOM-killed.

Loss: in_channels=70 (65 data + 5 gap_mask_input channels, verified
directly against the real H5 files -- NOT the 69ch/4-mask-channel schema
assumed in an earlier draft of this script, nor the 2-channel S1/S2-split
loss_mask some of train.py's generic helpers assume for OTHER datasets in
this project; this dataset's loss_mask is a single [N,1,H,W] combined
"score this pixel" bitmap). Uses plain equal-weight masked MSE, not
train.py's gap-weighted variant -- this dataset has no single verified
channel identifying "target day observed" to drive that upweighting (gap_
mask_input channel 2 is the best candidate, consistently sparser on both
splits, but correlation checks against loss_mask didn't cleanly confirm
it), so this deliberately doesn't guess at an unverified semantic rather
than silently bias the loss.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmi.model import UNet, count_parameters as count_params_unet  # noqa: E402
from model_convnextv2unet import ConvNeXtV2UNet, count_parameters as count_params_cnx  # noqa: E402

DATA_ROOT = Path("/lustre/home/mariyam/GMI_1C-R/inpainting_fixed")
N_OFFSETS = 5
PHYS_CH = 13


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class TeeLogger:
    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log = log_path.open("a", encoding="utf-8", buffering=1)

    def write(self, message: str):
        self.terminal.write(message); self.log.write(message)

    def flush(self):
        self.terminal.flush(); self.log.flush()


class StreamingH5Batches:
    """
    Reads batches directly from the H5 files on each pass -- never holds more
    than a few batches in RAM -- instead of preloading the full split. The
    70k-patch Config 2 dataset is ~800GB uncompressed (X+Y+masks, train+val
    combined); a full in-memory preload (what the smaller 130GB dual-STAIRTr
    dataset used successfully) hit this cluster's per-user memory cgroup
    limit and was OOM-killed at ~690GB resident. Each batch's row-range is
    split into n_workers contiguous sub-ranges read in parallel threads (the
    project's own measured fix for this Lustre mount's single-OST striping:
    ~60MB/s single-threaded vs ~832MB/s with 4 threads). No shuffling --
    sequential, matching the project's existing SequentialH5Batches
    convention for datasets too large to preload; the H5 files are written
    in a fixed (not necessarily random) patch order, same as every other
    sequential-mode run in this project.
    """
    def __init__(self, h5_path: Path, masks_h5_path: Path, batch_size: int,
                 x_mean65, x_std65, y_mean13, y_std13, n_read_workers: int = 4,
                 max_batches=None):
        self.h5_path = h5_path; self.masks_h5_path = masks_h5_path
        self.batch_size = batch_size
        self.x_mean65 = x_mean65; self.x_std65 = x_std65
        self.y_mean13 = y_mean13; self.y_std13 = y_std13
        self.n_read_workers = n_read_workers
        self.max_batches = max_batches
        with h5py.File(h5_path, "r") as f:
            self.n = f["X_gmi"].shape[0]

    def __len__(self):
        total = (self.n + self.batch_size - 1) // self.batch_size
        return min(total, self.max_batches) if self.max_batches else total

    @staticmethod
    def _read_parallel(ds_list, s, e, n_workers):
        """ds_list: list of (h5py.Dataset) to read the SAME [s:e] row-range
        from, in parallel sub-chunks of that one batch's range."""
        n = e - s
        chunk = math.ceil(n / n_workers)
        ranges = [(s + i * chunk, min(s + (i + 1) * chunk, e)) for i in range(n_workers)]
        ranges = [r for r in ranges if r[0] < r[1]]
        out = [None] * len(ds_list)

        def read_one(args):
            ds_idx, (rs, re) = args
            return ds_idx, rs, ds_list[ds_idx][rs:re]

        pieces = {i: [] for i in range(len(ds_list))}
        jobs = [(i, r) for i in range(len(ds_list)) for r in ranges]
        with ThreadPoolExecutor(max_workers=n_workers * len(ds_list)) as ex:
            for ds_idx, rs, arr in ex.map(read_one, jobs):
                pieces[ds_idx].append((rs, arr))
        for i in range(len(ds_list)):
            pieces[i].sort(key=lambda t: t[0])
            out[i] = np.concatenate([a for _, a in pieces[i]], axis=0)
        return out

    def __iter__(self):
        with h5py.File(self.h5_path, "r") as f, h5py.File(self.masks_h5_path, "r") as fm:
            xg = f["X_gmi"]; yds = f["Y"]; gap = fm["gap_mask_input"]; lmds = fm["loss_mask"]
            yielded = 0
            for start in range(0, self.n, self.batch_size):
                if self.max_batches is not None and yielded >= self.max_batches:
                    break
                end = min(start + self.batch_size, self.n)
                x_np, y_np, gap_np, lm_np = self._read_parallel([xg, yds, gap, lmds], start, end, self.n_read_workers)

                x_np = np.asarray(x_np, dtype=np.float32)
                x_np = (x_np - self.x_mean65) / self.x_std65
                gap_np = np.asarray(gap_np, dtype=np.float32)
                x_np = np.concatenate([x_np, gap_np], axis=1)  # 65 + 5 = 70 channels

                y_np = np.asarray(y_np, dtype=np.float32)
                y_np = (y_np - self.y_mean13) / self.y_std13
                y_np = np.nan_to_num(y_np, nan=0.0, copy=False)

                lm_np = np.asarray(lm_np, dtype=np.float32)  # [B,1,H,W]

                yielded += 1
                yield torch.from_numpy(x_np), torch.from_numpy(y_np), torch.from_numpy(lm_np)


def masked_mse_loss(pred, target, loss_mask1):
    """loss_mask1: [B,1,H,W] -- this dataset's actual mask schema is a single
    combined "score this pixel" bitmap (verified directly against the real
    H5 files: gap_mask_input is [N,5,H,W] -- one channel per t-2..t+2 offset,
    channel 2 markedly sparser (~0.45 vs ~0.70-0.72 observed-fraction on both
    train/val, consistent with being the deliberately-gapped target day) --
    loss_mask is [N,1,H,W], NOT the [N,2,H,W] S1/S2-split schema some of
    train.py's generic helpers assume for other datasets in this project.
    Deliberately NOT gap-weighting (train.py's masked_weighted_mse_loss
    upweights genuinely-gapped pixels 4x using a "day_t_observed" signal) --
    this dataset has no verified single channel for that; correlating
    loss_mask against each gap_mask_input channel did not cleanly confirm
    which one, so this uses plain equal-weight masked MSE rather than guess
    at an unverified semantic and silently bias the loss."""
    loss_mask13 = loss_mask1.expand(-1, 13, -1, -1)
    diff2 = (pred - target) ** 2
    denom = loss_mask13.sum().clamp_min(1.0)
    return (diff2 * loss_mask13).sum() / denom


def eval_rmse_kelvin(pred, target, loss_mask1, y_mean13, y_std13):
    loss_mask13 = loss_mask1.expand(-1, 13, -1, -1)
    pred_k = pred * y_std13 + y_mean13
    tgt_k = target * y_std13 + y_mean13
    diff2 = (pred_k - tgt_k) ** 2
    denom = loss_mask13.sum().clamp_min(1.0)
    mse = (diff2 * loss_mask13).sum() / denom
    return float(torch.sqrt(mse).item())


def append_csv(path: Path, row: dict) -> None:
    fieldnames = ["timestamp", "epoch", "train_loss", "val_loss", "val_rmse_K", "lr",
                  "best_val_loss_so_far", "best_epoch", "is_best", "seconds_epoch"]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["unet", "convnextv2"], required=True)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--val-batch-size", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--scheduler-patience", type=int, default=5)
    p.add_argument("--scheduler-factor", type=float, default=0.5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--early-stop-patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--log-every", type=int, default=500)
    return p


def main():
    args = build_parser().parse_args()
    seed_everything(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = TeeLogger(args.save_dir / "train.log")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    print(f"Args: {vars(args)}")
    print("=" * 80)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    norm_stats = json.loads((DATA_ROOT / "norm_stats_config1b.json").read_text())
    x_mean13 = np.asarray(norm_stats["x_mean"], dtype=np.float32)
    x_std13 = np.asarray(norm_stats["x_std"], dtype=np.float32)
    x_mean65 = np.tile(x_mean13, N_OFFSETS).reshape(1, -1, 1, 1)
    x_std65 = np.tile(x_std13, N_OFFSETS).reshape(1, -1, 1, 1)
    y_mean13_np = np.asarray(norm_stats["y_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
    y_std13_np = np.asarray(norm_stats["y_std"], dtype=np.float32).reshape(1, -1, 1, 1)

    train_batches = StreamingH5Batches(
        DATA_ROOT / "train_inpaint_tk2_70k.h5", DATA_ROOT / "train_inpaint_tk2_70k_masks.h5",
        args.batch_size, x_mean65, x_std65, y_mean13_np, y_std13_np,
        n_read_workers=4, max_batches=args.max_train_batches,
    )
    val_batches = StreamingH5Batches(
        DATA_ROOT / "val_inpaint_tk2_9k.h5", DATA_ROOT / "val_inpaint_tk2_9k_masks.h5",
        args.val_batch_size, x_mean65, x_std65, y_mean13_np, y_std13_np,
        n_read_workers=4, max_batches=args.max_val_batches,
    )
    print(f"Train: {train_batches.n} patches, {len(train_batches)} batches/epoch (streamed, not preloaded)")
    print(f"Val:   {val_batches.n} patches, {len(val_batches)} batches/epoch (streamed, not preloaded)")

    in_channels = 65 + 5
    if args.model == "unet":
        model = UNet(in_channels=in_channels, out_channels=13, base_filters=(8, 16, 32, 64),
                      use_batchnorm=False, final_activation="identity").to(device)
        n_params = count_params_unet(model)
    else:
        model = ConvNeXtV2UNet(in_channels=in_channels, out_channels=13, base_filters=(8, 16, 32, 64),
                                n_blocks_per_stage=2, final_activation="identity").to(device)
        n_params = count_params_cnx(model)
    print(f"Model: {args.model} in_channels={in_channels} out_channels=13 parameters={n_params:,}")

    y_mean13 = torch.tensor(y_mean13_np, dtype=torch.float32, device=device)
    y_std13 = torch.tensor(y_std13_np, dtype=torch.float32, device=device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=args.scheduler_patience,
                                                       factor=args.scheduler_factor, min_lr=args.min_lr)

    history_csv = args.save_dir / "history.csv"
    best_val = float("inf"); best_epoch = -1; epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        model.train()
        running_loss = 0.0
        n_batches_total = len(train_batches)
        n_batches_run = 0
        for step, (x, y, lm) in enumerate(train_batches, start=1):
            if args.max_train_batches is not None and step > args.max_train_batches:
                break
            n_batches_run = step
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            lm = lm.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = masked_mse_loss(pred, y, lm)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if step % args.log_every == 0 or step == n_batches_total:
                print(f"[epoch {epoch:03d} step {step:05d}/{n_batches_total}] "
                      f"batch_loss={loss.item():.4f} running_train_loss={running_loss/step:.4f}", flush=True)

        train_loss = running_loss / max(1, n_batches_run)

        model.eval()
        val_loss_sum = 0.0; val_rmse_sum = 0.0; n_val_batches = 0
        with torch.no_grad():
            for step, (x, y, lm) in enumerate(val_batches, start=1):
                if args.max_val_batches is not None and step > args.max_val_batches:
                    break
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                lm = lm.to(device, non_blocking=True)
                pred = model(x)
                vloss = masked_mse_loss(pred, y, lm)
                vrmse = eval_rmse_kelvin(pred, y, lm, y_mean13, y_std13)
                val_loss_sum += vloss.item(); val_rmse_sum += vrmse; n_val_batches += 1

        val_loss = val_loss_sum / max(1, n_val_batches)
        val_rmse = val_rmse_sum / max(1, n_val_batches)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss; best_epoch = epoch; epochs_without_improvement = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_loss": val_loss,
                        "val_rmse_K": val_rmse, "args": vars(args)}, args.save_dir / f"best_{args.model}.pt")
            print(f"  Saved new best model: val_loss={val_loss:.6f} (val RMSE={val_rmse:.3f}K)")
        else:
            epochs_without_improvement += 1

        lr_now = optimizer.param_groups[0]["lr"]
        seconds = (time.time() - t_epoch) / 60.0
        print(f"Epoch [{epoch:03d}/{args.epochs}] train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
              f"val_RMSE={val_rmse:.3f}K best_val={best_val:.6f} best_epoch={best_epoch} "
              f"lr={lr_now:.2e} time={seconds:.1f} min")

        append_csv(history_csv, {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "epoch": epoch,
                                  "train_loss": train_loss, "val_loss": val_loss, "val_rmse_K": val_rmse,
                                  "lr": lr_now, "best_val_loss_so_far": best_val, "best_epoch": best_epoch,
                                  "is_best": is_best, "seconds_epoch": seconds * 60.0})
        scheduler.step(val_loss)

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.early_stop_patience} epochs)")
            break

    print(f"Done. Best val_loss={best_val:.6f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
