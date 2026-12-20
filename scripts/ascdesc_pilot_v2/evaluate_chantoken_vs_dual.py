#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical pooled comparison: plain dual STAIR-Tr (8.638K self-reported)
vs. the channel-as-token variant (7.719K self-reported), over the FULL
validation set (1,430 patches) -- not cherry-picked examples.

Reports, for both models:
  - per-channel RMSE (asc and desc separately), pooled across all patches
  - land / ocean / coast breakdown (FRLAND thresholds: >0.8 land, <0.1
    ocean, 0.3-0.7 coast), pooled across all channels
  - the asc/desc separation check (real vs. predicted asc-desc contrast,
    ratio + correlation) -- re-run on chantoken to see whether the new
    channel-attention axis actually fixed the collapse, not just improved
    overall RMSE incidentally
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
import xarray as xr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "GMI_project"))
from gmi.model import STAIRTr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_chantoken import STAIRTrChanToken

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_dual"
FRLAND_FILE = Path("/lustre/home/mariyam/FRLAND_on_GMIgrid.nc")

S1_CHANNELS = ["10V", "10H", "19V", "19H", "23V", "37V", "37H", "89V", "89H"]
S2_CHANNELS = ["166V", "166H", "183pm3V", "183pm7V"]
ALL_CHANNELS = S1_CHANNELS + S2_CHANNELS

PATCH_SIZE = 160
N_TEMPORAL = 5
BATCH = 16
MODEL_NAMES = ["dual", "chan"]


def unscale13(v, p1, p99):
    return (v + 1.0) / 2.0 * (p99 - p1) + p1


def load_dual(path: Path) -> STAIRTr:
    model = STAIRTr(in_channels=26, out_channels=26, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                     enc_channels=8, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6,
                     temporal_mode="learned", patch_mode="nonoverlap", use_global=False, use_skip_decoder=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    print(f"loaded {path.name}: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K")
    return model


def load_chantoken(path: Path) -> STAIRTrChanToken:
    model = STAIRTrChanToken(n_channels=26, n_temporal=N_TEMPORAL, patch_size=16, img_size=160,
                              enc_mid=32, enc_channels=4, d_model=128, n_heads=8, ffn_dim=512, n_blocks=6)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    print(f"loaded {path.name}: epoch={ckpt['epoch']} val_rmse={ckpt['val_rmse_K']:.3f}K")
    return model


def main():
    norm_stats = json.loads((ROOT / "data" / "norm_stats_pilot.json").read_text())
    p1 = torch.tensor(norm_stats["y_p1"], dtype=torch.float32).view(1, 13, 1, 1)
    p99 = torch.tensor(norm_stats["y_p99"], dtype=torch.float32).view(1, 13, 1, 1)

    models = {"dual": load_dual(ROOT / "checkpoints_ascdesc_dual" / "best_stairtr_dual.pt"),
              "chan": load_chantoken(ROOT / "checkpoints_ascdesc_chantoken" / "best_stairtr_chantoken.pt")}

    frland_ds = xr.open_dataset(FRLAND_FILE)
    frland = frland_ds["FRLAND"].values
    frland_ds.close()

    sumsq_ch = {m: np.zeros(26) for m in MODEL_NAMES}
    n_ch = np.zeros(26)

    surf_names = ["land", "ocean", "coast"]
    sumsq_surf = {m: {s: 0.0 for s in surf_names} for m in MODEL_NAMES}
    n_surf = {s: 0.0 for s in surf_names}

    sep_sum_true = np.zeros(13); sep_sumsq_true = np.zeros(13); sep_n = np.zeros(13)
    sep_sum_pred = {m: np.zeros(13) for m in MODEL_NAMES}
    sep_sumsq_pred = {m: np.zeros(13) for m in MODEL_NAMES}
    sep_cross = {m: np.zeros(13) for m in MODEL_NAMES}

    with h5py.File(DATA_DIR / "val_ascdesc_dual.h5", "r") as f, \
         h5py.File(DATA_DIR / "val_ascdesc_dual_masks.h5", "r") as fm:

        n = f["X_gmi"].shape[0]
        row0_all = f["row0"][:]; col0_all = f["col0"][:]

        for s in range(0, n, BATCH):
            e = min(s + BATCH, n)
            x = f["X_gmi"][s:e].astype(np.float32)
            y = f["Y"][s:e].astype(np.float32)
            loss_mask = fm["loss_mask"][s:e].astype(np.float32)        # [B,2,H,W]
            gap = fm["gap_mask_input"][s:e, 0]                          # [B,2,H,W] target-day natural validity

            b = e - s
            x_t = torch.from_numpy(x).view(b, N_TEMPORAL, 26, PATCH_SIZE, PATCH_SIZE)
            y_t = torch.from_numpy(y)

            gt_asc_k = unscale13(y_t[:, :13], p1, p99).numpy()
            gt_desc_k = unscale13(y_t[:, 13:], p1, p99).numpy()
            true_diff = gt_asc_k - gt_desc_k
            y_k_26 = np.concatenate([gt_asc_k, gt_desc_k], axis=1)

            weight26 = np.concatenate([
                np.repeat(loss_mask[:, 0:1], 13, axis=1),
                np.repeat(loss_mask[:, 1:2], 13, axis=1),
            ], axis=1)
            n_ch += weight26.sum(axis=(0, 2, 3))

            co_valid = (gap[:, 0] > 0) & (gap[:, 1] > 0)
            for c in range(13):
                td_c = true_diff[:, c][co_valid]
                sep_sum_true[c] += td_c.sum()
                sep_sumsq_true[c] += (td_c.astype(np.float64) ** 2).sum()
                sep_n[c] += td_c.size

            pred_k_by_model = {}
            with torch.no_grad():
                for name, model in models.items():
                    pred = model(x_t).numpy()
                    pred_asc_k = unscale13(torch.from_numpy(pred[:, :13]), p1, p99).numpy()
                    pred_desc_k = unscale13(torch.from_numpy(pred[:, 13:]), p1, p99).numpy()
                    pred_k_26 = np.concatenate([pred_asc_k, pred_desc_k], axis=1)
                    pred_k_by_model[name] = pred_k_26

                    diff2 = (pred_k_26 - y_k_26) ** 2 * weight26
                    sumsq_ch[name] += diff2.sum(axis=(0, 2, 3))

                    pred_diff = pred_asc_k - pred_desc_k
                    for c in range(13):
                        td_c = true_diff[:, c][co_valid]
                        pd_c = pred_diff[:, c][co_valid]
                        sep_sum_pred[name][c] += pd_c.sum()
                        sep_sumsq_pred[name][c] += (pd_c.astype(np.float64) ** 2).sum()
                        sep_cross[name][c] += (td_c.astype(np.float64) * pd_c.astype(np.float64)).sum()

            for bi in range(b):
                r, c = int(row0_all[s + bi]), int(col0_all[s + bi])
                patch_frland = frland[r:r + PATCH_SIZE, c:c + PATCH_SIZE]
                surf_masks = {"land": patch_frland > 0.8, "ocean": patch_frland < 0.1,
                              "coast": (patch_frland >= 0.3) & (patch_frland <= 0.7)}
                w_bi0 = weight26[bi, 0]  # [H,W] asc-channel-0 weight map, representative scored region
                for surf, smask in surf_masks.items():
                    sel = smask & (w_bi0 > 0)
                    if not sel.any():
                        continue
                    n_surf[surf] += float(weight26[bi][:, sel].sum())
                    for name in MODEL_NAMES:
                        diff2_bi = (pred_k_by_model[name][bi] - y_k_26[bi]) ** 2 * weight26[bi]
                        sumsq_surf[name][surf] += float(diff2_bi[:, sel].sum())

            print(f"  processed {e}/{n}", flush=True)

    print("\n=== Per-channel RMSE (pooled, asc+desc as 26 separate columns) ===")
    print(f"{'channel':12s} {'dual_K':>9s} {'chan_K':>9s} {'improve':>9s}")
    ch26_names = [f"{c}_asc" for c in ALL_CHANNELS] + [f"{c}_desc" for c in ALL_CHANNELS]
    rows = []
    for i, nm in enumerate(ch26_names):
        rd = np.sqrt(sumsq_ch["dual"][i] / n_ch[i]) if n_ch[i] > 0 else float("nan")
        rc = np.sqrt(sumsq_ch["chan"][i] / n_ch[i]) if n_ch[i] > 0 else float("nan")
        rows.append({"channel": nm, "dual_K": float(rd), "chan_K": float(rc), "n": int(n_ch[i])})
        print(f"{nm:12s} {rd:9.3f} {rc:9.3f} {rd-rc:+9.3f}")

    pooled_dual = np.sqrt(sumsq_ch["dual"].sum() / n_ch.sum())
    pooled_chan = np.sqrt(sumsq_ch["chan"].sum() / n_ch.sum())
    print(f"\n{'POOLED':12s} {pooled_dual:9.3f} {pooled_chan:9.3f} {pooled_dual-pooled_chan:+9.3f}")

    print("\n=== Land / ocean / coast (pooled across all 26 channels) ===")
    surf_rows = {}
    for surf in surf_names:
        rd = np.sqrt(sumsq_surf["dual"][surf] / n_surf[surf]) if n_surf[surf] > 0 else float("nan")
        rc = np.sqrt(sumsq_surf["chan"][surf] / n_surf[surf]) if n_surf[surf] > 0 else float("nan")
        surf_rows[surf] = {"dual_K": float(rd), "chan_K": float(rc), "n": int(n_surf[surf])}
        print(f"{surf:8s} dual={rd:7.3f}K  chan={rc:7.3f}K  n={int(n_surf[surf])}")

    print("\n=== AscDesc separation check (per model) ===")
    sep_rows = {m: [] for m in MODEL_NAMES}
    pooled_sep = {}
    for name in MODEL_NAMES:
        print(f"-- {name} --")
        for c, chname in enumerate(ALL_CHANNELS):
            nc = sep_n[c]
            mean_true = sep_sum_true[c] / nc
            mean_pred = sep_sum_pred[name][c] / nc
            rms_true = np.sqrt(sep_sumsq_true[c] / nc)
            rms_pred = np.sqrt(sep_sumsq_pred[name][c] / nc)
            var_true = sep_sumsq_true[c] / nc - mean_true ** 2
            var_pred = sep_sumsq_pred[name][c] / nc - mean_pred ** 2
            cov = sep_cross[name][c] / nc - mean_true * mean_pred
            corr = cov / np.sqrt(max(var_true, 1e-12) * max(var_pred, 1e-12))
            ratio = rms_pred / rms_true if rms_true > 0 else float("nan")
            sep_rows[name].append({"channel": chname, "true_rms_K": float(rms_true), "pred_rms_K": float(rms_pred),
                                     "ratio": float(ratio), "corr": float(corr)})
            print(f"  {chname:10s} true={rms_true:7.3f} pred={rms_pred:7.3f} ratio={ratio:.3f} corr={corr:.3f}")
        pt = np.sqrt(sep_sumsq_true.sum() / sep_n.sum())
        pp = np.sqrt(sep_sumsq_pred[name].sum() / sep_n.sum())
        pooled_sep[name] = {"true_rms_K": float(pt), "pred_rms_K": float(pp), "ratio": float(pp / pt)}
        print(f"  POOLED: true={pt:.3f} pred={pp:.3f} ratio={pp/pt:.3f}")

    out = {
        "per_channel_26": rows,
        "pooled_26ch": {"dual_K": float(pooled_dual), "chan_K": float(pooled_chan)},
        "surface": surf_rows,
        "separation": {m: {"pooled": pooled_sep[m], "per_channel": sep_rows[m]} for m in MODEL_NAMES},
    }
    (ROOT / "chantoken_vs_dual_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {ROOT / 'chantoken_vs_dual_eval.json'}")


if __name__ == "__main__":
    main()
