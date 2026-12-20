#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STAIRTr pilot trainer (asc/desc diagnostic follow-up).

Reconstructed, not literally reused: the original training script that
produced checkpoints_stairtr/ is lost (this repo had zero git commits since
July 2026, through the whole stairtr/ablation/inpaint/picl experiment run).
What's reproduced faithfully:
  - gmi.model.STAIRTr, default config (verified: in_channels=13 instantiation
    gives exactly 3,378,573 params, matching the surviving training log)
  - hyperparameters from checkpoints_stairtr_train.log: lr=1e-4, batch=8,
    weight_decay=0.01, StepLR(step=10, gamma=0.5), seed=42, early-stop
    patience=10, up to 100 epochs
  - masked-MSE loss (loss_mask gates which target pixels are scored)
What's a documented substitute (original formula lost):
  - the exact target percentile-scaling formula (we use train-split 1st/99th
    percentile -> [-1,1], computed in build_stairtr_pilot_data.py)

Usage:
  CUDA_VISIBLE_DEVICES=3 python train_stairtr_pilot.py \
      --variant mixed --data-dir data --save-dir checkpoints_mixed_pilot
  CUDA_VISIBLE_DEVICES=5 python train_stairtr_pilot.py \
      --variant ascdesc --data-dir data --save-dir checkpoints_ascdesc_pilot
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

import math
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr, count_parameters  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class TeeLogger:
    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log = log_path.open("a", encoding="utf-8", buffering=1)

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def parallel_read_dataset(h5_path: Path, dataset_name: str, n_workers: int = 4) -> np.ndarray:
    """Multi-threaded full-dataset read: this Lustre filesystem's H5 files are
    single-OST-striped, capping a single-threaded contiguous read around
    60 MB/s regardless of idle CPUs (documented precedent: GMI_project/train.py's
    own parallel_read_dataset, ~13.7x speedup at 4 threads). Our train H5s are
    56-77 GB, so this matters a lot here too."""
    with h5py.File(h5_path, "r") as f:
        shape = f[dataset_name].shape
        dtype = f[dataset_name].dtype
        n = shape[0]

    chunk = math.ceil(n / n_workers)
    ranges = [(i * chunk, min((i + 1) * chunk, n)) for i in range(n_workers)]
    ranges = [r for r in ranges if r[0] < r[1]]

    def read_range(rng):
        s, e = rng
        with h5py.File(h5_path, "r") as f:
            return s, np.asarray(f[dataset_name][s:e])

    out = np.empty(shape, dtype=dtype)
    with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        for s, arr in ex.map(read_range, ranges):
            out[s:s + arr.shape[0]] = arr
    return out


def load_full_h5(h5_path: Path, masks_h5_path: Path, n_load_workers: int = 4) -> dict:
    t0 = time.time()
    X = parallel_read_dataset(h5_path, "X_gmi", n_load_workers).astype(np.float32, copy=False)
    Y = parallel_read_dataset(h5_path, "Y", n_load_workers).astype(np.float32, copy=False)
    with h5py.File(h5_path, "r") as f:
        day_A = f["day_A"][:]
    loss_mask = parallel_read_dataset(masks_h5_path, "loss_mask", n_load_workers).astype(np.float32, copy=False)
    print(f"  loaded {h5_path.name}: X_gmi{X.shape} Y{Y.shape} in {time.time()-t0:.1f}s "
          f"({(X.nbytes+Y.nbytes+loss_mask.nbytes)/1e9:.2f} GB)", flush=True)
    return {"X": X, "Y": Y, "loss_mask": loss_mask, "day_A": day_A, "n": X.shape[0]}


class InMemoryBatches:
    def __init__(self, data: dict, batch_size: int, n_temporal: int, shuffle: bool, seed: int):
        self.X = data["X"]
        self.Y = data["Y"]
        self.loss_mask = data["loss_mask"]
        self.n = data["n"]
        self.batch_size = batch_size
        self.n_temporal = n_temporal
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.n_ch_per_slot = self.X.shape[1] // n_temporal

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.rng.permutation(self.n) if self.shuffle else np.arange(self.n)
        for start in range(0, self.n, self.batch_size):
            idx = order[start:start + self.batch_size]
            idx_sorted = np.sort(idx)  # contiguous-ish fancy indexing is cheaper on the in-RAM array
            x = self.X[idx_sorted]  # [B, n_temporal*C, H, W]
            y = self.Y[idx_sorted]  # [B, 13, H, W]
            m = self.loss_mask[idx_sorted]  # [B, 1, H, W]
            B, _, H, W = x.shape
            x = x.reshape(B, self.n_temporal, self.n_ch_per_slot, H, W)
            yield (
                torch.from_numpy(x),
                torch.from_numpy(y),
                torch.from_numpy(m),
            )


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    # loss_mask: [B,1,H,W] -> broadcast to 13 channels
    weight = loss_mask.expand_as(target)
    diff2 = (pred - target) ** 2
    denom = weight.sum().clamp_min(1.0)
    return (diff2 * weight).sum() / denom


def rmse_kelvin(pred: torch.Tensor, target: torch.Tensor, loss_mask: torch.Tensor,
                 p1: torch.Tensor, p99: torch.Tensor) -> float:
    """Un-scale from the percentile-[-1,1] space back to real Kelvin, RMSE over
    masked (loss_mask==1) pixels only, matching the original log's reporting
    convention ('val_RMSE=...K')."""
    def unscale(v):
        return (v + 1.0) / 2.0 * (p99 - p1) + p1

    weight = loss_mask.expand_as(target)
    pred_k = unscale(pred)
    tgt_k = unscale(target)
    diff2 = (pred_k - tgt_k) ** 2
    denom = weight.sum().clamp_min(1.0)
    mse = (diff2 * weight).sum() / denom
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STAIRTr pilot trainer (mixed vs ascdesc)")
    p.add_argument("--variant", choices=["mixed", "ascdesc"], required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--n-temporal", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--val-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lr-decay-every", type=int, default=10)
    p.add_argument("--lr-decay-factor", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--max-train-batches", type=int, default=None, help="debug only")
    p.add_argument("--max-val-batches", type=int, default=None, help="debug only")
    p.add_argument("--log-every", type=int, default=200)
    return p


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.save_dir / "train.log"
    sys.stdout = TeeLogger(log_path)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    print(f"Args: {vars(args)}")
    print("=" * 80)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    norm_stats = json.loads((args.data_dir / "norm_stats_pilot.json").read_text())
    p1 = torch.tensor(norm_stats["y_p1"], dtype=torch.float32, device=device).view(1, 13, 1, 1)
    p99 = torch.tensor(norm_stats["y_p99"], dtype=torch.float32, device=device).view(1, 13, 1, 1)

    train_h5 = args.data_dir / f"train_{args.variant}.h5"
    train_masks = args.data_dir / f"train_{args.variant}_masks.h5"
    val_h5 = args.data_dir / f"val_{args.variant}.h5"
    val_masks = args.data_dir / f"val_{args.variant}_masks.h5"

    print(f"[train] loading {train_h5} ...")
    train_data = load_full_h5(train_h5, train_masks)
    print(f"[val] loading {val_h5} ...")
    val_data = load_full_h5(val_h5, val_masks)

    in_channels = train_data["X"].shape[1] // args.n_temporal
    print(f"in_channels per temporal slot: {in_channels} (n_temporal={args.n_temporal})")

    train_batches = InMemoryBatches(train_data, args.batch_size, args.n_temporal, shuffle=True, seed=args.seed)
    val_batches = InMemoryBatches(val_data, args.val_batch_size, args.n_temporal, shuffle=False, seed=args.seed)

    model = STAIRTr(
        in_channels=in_channels, out_channels=13, n_temporal=args.n_temporal,
        patch_size=16, img_size=160, enc_channels=8, d_model=128, n_heads=8,
        ffn_dim=512, n_blocks=6, temporal_mode="learned", patch_mode="nonoverlap",
        use_global=False, use_skip_decoder=False,
    ).to(device)
    n_params = count_parameters(model)
    print(f"Model: STAIRTr n_temporal={args.n_temporal} parameters={n_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)  # ledger confirms AdamW, not Adam, matches the paper spec exactly
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_every, gamma=args.lr_decay_factor)

    history_csv = args.save_dir / "history.csv"
    best_val = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        model.train()
        running_loss = 0.0
        n_batches_total = len(train_batches)
        n_batches_run = 0
        for step, (x, y, m) in enumerate(train_batches, start=1):
            if args.max_train_batches is not None and step > args.max_train_batches:
                break
            n_batches_run = step
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = masked_mse_loss(pred, y, m)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % args.log_every == 0 or step == n_batches_total:
                print(f"[epoch {epoch:03d} step {step:05d}/{n_batches_total}] "
                      f"batch_loss={loss.item():.4f} running_train_loss={running_loss/step:.4f}", flush=True)

        train_loss = running_loss / max(1, n_batches_run)

        model.eval()
        val_loss_sum = 0.0
        val_rmse_sum = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for step, (x, y, m) in enumerate(val_batches, start=1):
                if args.max_val_batches is not None and step > args.max_val_batches:
                    break
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                pred = model(x)
                vloss = masked_mse_loss(pred, y, m)
                vrmse = rmse_kelvin(pred, y, m, p1, p99)
                val_loss_sum += vloss.item()
                val_rmse_sum += vrmse
                n_val_batches += 1

        val_loss = val_loss_sum / max(1, n_val_batches)
        val_rmse = val_rmse_sum / max(1, n_val_batches)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            ckpt_path = args.save_dir / f"best_stairtr_{args.variant}.pt"
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_loss": val_loss, "val_rmse_K": val_rmse,
                "args": vars(args), "in_channels": in_channels,
            }, ckpt_path)
            print(f"  Saved new best model: val_loss={val_loss:.6f} (val RMSE={val_rmse:.3f}K)")
        else:
            epochs_without_improvement += 1

        lr_now = optimizer.param_groups[0]["lr"]
        seconds = (time.time() - t_epoch) / 60.0
        print(f"Epoch [{epoch:03d}/{args.epochs}] train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
              f"val_RMSE={val_rmse:.3f}K best_val={best_val:.6f} best_epoch={best_epoch} "
              f"lr={lr_now:.2e} time={seconds:.1f} min")

        append_csv(history_csv, {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss, "val_rmse_K": val_rmse,
            "lr": lr_now, "best_val_loss_so_far": best_val, "best_epoch": best_epoch,
            "is_best": is_best, "seconds_epoch": seconds * 60.0,
        })

        scheduler.step()

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.early_stop_patience} epochs)")
            break

    print(f"Done. Best val_loss={best_val:.6f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
