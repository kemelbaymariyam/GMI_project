#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-frequency version of the dual-output STAIR-Tr: same architecture,
same n_temporal=5 (t-2,t-1,target,t+1,t+2 -- temporal context unchanged),
same data/loss/optimizer/schedule as train_stairtr_dual.py, but each
temporal slot now carries only 2 channels (one frequency's asc + desc)
instead of all 26 -- to test whether narrowing to a single frequency
(37V by default) helps, isolated from the channel-as-token question
(with only 2 channels there's effectively nothing for a channel-attention
axis to do, so this deliberately uses the PLAIN dual architecture, not
the channel-as-token variant).

No new data build: slices the existing data_dual/*.h5 files (which already
hold all 13 channels per pass) down to the one requested frequency at load
time, in memory -- channel indices are computed directly from the project's
fixed ALL_CHANNELS ordering, not guessed.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python3 train_stairtr_dual_singlechannel.py --channel 37V --save-dir checkpoints_ascdesc_dual_37V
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
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr, count_parameters  # noqa: E402

N_TEMPORAL = 5
S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS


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


def parallel_read_dataset(h5_path: Path, dataset_name: str, n_workers: int = 4) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        shape = f[dataset_name].shape; dtype = f[dataset_name].dtype; n = shape[0]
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


def slot_channel_indices(ch_idx: int) -> list:
    """X_gmi is [N,130,H,W] = 5 slots x 26ch (13 asc + 13 desc). Returns the
    10 flat indices [s0_asc,s0_desc,s1_asc,s1_desc,...] for one frequency,
    already in the (5,2,H,W)-reshapable order the model expects."""
    idxs = []
    for slot in range(N_TEMPORAL):
        idxs.append(slot * 26 + ch_idx)
        idxs.append(slot * 26 + 13 + ch_idx)
    return idxs


def load_full_h5_singlechannel(h5_path: Path, masks_h5_path: Path, ch_idx: int, n_load_workers: int = 4) -> dict:
    t0 = time.time()
    X_full = parallel_read_dataset(h5_path, "X_gmi", n_load_workers).astype(np.float32, copy=False)
    idxs = slot_channel_indices(ch_idx)
    X = X_full[:, idxs, :, :].copy()  # [N,10,H,W]
    del X_full

    Y_full = parallel_read_dataset(h5_path, "Y", n_load_workers).astype(np.float32, copy=False)
    Y = Y_full[:, [ch_idx, 13 + ch_idx], :, :].copy()  # [N,2,H,W]
    del Y_full

    loss_mask = parallel_read_dataset(masks_h5_path, "loss_mask", n_load_workers).astype(np.float32, copy=False)  # [N,2,H,W]
    print(f"  loaded {h5_path.name} (single-channel slice): X{X.shape} Y{Y.shape} in {time.time()-t0:.1f}s "
          f"({(X.nbytes+Y.nbytes+loss_mask.nbytes)/1e9:.2f} GB)", flush=True)
    return {"X": X, "Y": Y, "loss_mask": loss_mask, "n": X.shape[0]}


class InMemoryBatches:
    def __init__(self, data: dict, batch_size: int, shuffle: bool, seed: int):
        self.X = data["X"]; self.Y = data["Y"]; self.loss_mask = data["loss_mask"]
        self.n = data["n"]; self.batch_size = batch_size; self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.rng.permutation(self.n) if self.shuffle else np.arange(self.n)
        for start in range(0, self.n, self.batch_size):
            idx = np.sort(order[start:start + self.batch_size])
            x = self.X[idx]; y = self.Y[idx]; m = self.loss_mask[idx]
            B, _, H, W = x.shape
            x = x.reshape(B, N_TEMPORAL, 2, H, W)
            yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def dual_masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    # pred/target: [B,2,H,W]; loss_mask: [B,2,H,W] -- already 1 channel per pass, no expand needed
    diff2 = (pred - target) ** 2
    denom = loss_mask.sum().clamp_min(1.0)
    return (diff2 * loss_mask).sum() / denom


def dual_rmse_kelvin(pred, target, loss_mask, p1, p99):
    def unscale(v):
        return (v + 1.0) / 2.0 * (p99 - p1) + p1
    pred_k = unscale(pred)
    tgt_k = unscale(target)
    diff2 = (pred_k - tgt_k) ** 2
    denom = loss_mask.sum().clamp_min(1.0)
    mse = (diff2 * loss_mask).sum() / denom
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
    p = argparse.ArgumentParser(description="Single-frequency dual-output STAIR-Tr trainer")
    p.add_argument("--channel", type=str, default="37V", choices=ALL_CHANNELS)
    p.add_argument("--data-dir", type=Path, default=Path("data_dual"))
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--val-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lr-decay-every", type=int, default=10)
    p.add_argument("--lr-decay-factor", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--log-every", type=int, default=200)
    return p


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = TeeLogger(args.save_dir / "train.log")
    ch_idx = ALL_CHANNELS.index(args.channel)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    print(f"Args: {vars(args)}  channel_idx={ch_idx}")
    print("=" * 80)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    norm_stats = json.loads((Path(__file__).resolve().parent / "data" / "norm_stats_pilot.json").read_text())
    p1 = torch.tensor(norm_stats["y_p1"][ch_idx], dtype=torch.float32, device=device)
    p99 = torch.tensor(norm_stats["y_p99"][ch_idx], dtype=torch.float32, device=device)

    train_data = load_full_h5_singlechannel(args.data_dir / "train_ascdesc_dual.h5",
                                              args.data_dir / "train_ascdesc_dual_masks.h5", ch_idx)
    val_data = load_full_h5_singlechannel(args.data_dir / "val_ascdesc_dual.h5",
                                           args.data_dir / "val_ascdesc_dual_masks.h5", ch_idx)

    train_batches = InMemoryBatches(train_data, args.batch_size, shuffle=True, seed=args.seed)
    val_batches = InMemoryBatches(val_data, args.val_batch_size, shuffle=False, seed=args.seed)

    model = STAIRTr(
        in_channels=2, out_channels=2, n_temporal=N_TEMPORAL,
        patch_size=16, img_size=160, enc_channels=8, d_model=128, n_heads=8,
        ffn_dim=512, n_blocks=6, temporal_mode="learned", patch_mode="nonoverlap",
        use_global=False, use_skip_decoder=False,
    ).to(device)
    print(f"Model: STAIRTr single-channel({args.channel}) n_temporal={N_TEMPORAL} in_ch=2 out_ch=2 "
          f"parameters={count_parameters(model):,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_every, gamma=args.lr_decay_factor)

    history_csv = args.save_dir / "history.csv"
    best_val = float("inf"); best_epoch = -1; epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        model.train()
        running_loss = 0.0
        n_batches_total = len(train_batches)
        n_batches_run = 0
        for step, (x, y, m) in enumerate(train_batches, start=1):
            n_batches_run = step
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True); m = m.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = dual_masked_mse_loss(pred, y, m)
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
            for step, (x, y, m) in enumerate(val_batches, start=1):
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True); m = m.to(device, non_blocking=True)
                pred = model(x)
                vloss = dual_masked_mse_loss(pred, y, m)
                vrmse = dual_rmse_kelvin(pred, y, m, p1, p99)
                val_loss_sum += vloss.item(); val_rmse_sum += vrmse; n_val_batches += 1

        val_loss = val_loss_sum / max(1, n_val_batches)
        val_rmse = val_rmse_sum / max(1, n_val_batches)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss; best_epoch = epoch; epochs_without_improvement = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_loss": val_loss,
                        "val_rmse_K": val_rmse, "channel": args.channel, "args": vars(args)},
                       args.save_dir / "best_stairtr_dual_singlechannel.pt")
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
        scheduler.step()

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.early_stop_patience} epochs)")
            break

    print(f"Done. Best val_loss={best_val:.6f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
