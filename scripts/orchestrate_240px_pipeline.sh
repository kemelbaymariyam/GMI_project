#!/bin/bash
# Fully-automated pipeline: wait for 240px extraction -> sanity-check ->
# derive masks -> smoke-test -> launch fine-tuning. Each step is checked
# before the next runs; any failure aborts (set -e) with a clear message
# in the log instead of silently continuing.
set -e -o pipefail

source /lustre/home/mariyam/miniconda3/etc/profile.d/conda.sh
conda activate gmi_torch_new

PROJECT=/lustre/home/mariyam/GMI_project
DATA=/lustre/home/mariyam/GMI_1C-R
cd "$PROJECT"

TRAIN_H5="$DATA/fixed_train_240px/train_fixed_240px_20k.h5"
VAL_H5="$DATA/fixed_val_240px/val_fixed_240px_2700.h5"
TRAIN_MASKS="$DATA/fixed_train_240px/train_fixed_240px_20k_masks.h5"
VAL_MASKS="$DATA/fixed_val_240px/val_fixed_240px_2700_masks.h5"
NORM_STATS="$DATA/fixed_train/norm_stats.json"
BASE_CKPT="$PROJECT/checkpoints_masked_v1/best_unet.pt"
SAVE_DIR="$PROJECT/checkpoints_240ft_v1"
SMOKE_DIR="${SAVE_DIR}_smoketest"

echo "=== [$(date)] 240px pipeline started ==="

echo "--- Step 1: waiting for extraction processes to finish (matched by cmdline, not fixed PID) ---"
for pattern in "build_train_h5.py.*train_fixed_240px_20k" "build_val_h5.py.*val_fixed_240px_2700"; do
    while pgrep -f "$pattern" > /dev/null; do
        sleep 30
    done
    echo "  process matching '$pattern' exited at $(date)"
done
# give the filesystem a moment to release any lingering file locks
sleep 10

echo "--- Step 2: sanity-checking extracted H5 files ---"
python3 - "$TRAIN_H5" "$VAL_H5" <<'PYEOF'
import sys, h5py, numpy as np
targets = {sys.argv[1]: 20000, sys.argv[2]: 2700}
for path, target in targets.items():
    with h5py.File(path, "r") as f:
        n = f["X_gmi"].shape[0]
        print(f"{path}: n={n} target={target} X_gmi={f['X_gmi'].shape} Y={f['Y'].shape}", flush=True)
        assert n > 0.9 * target, f"{path}: only {n} patches written (<90% of target {target})"
        x_sample = f["X_gmi"][:50]
        y_sample = f["Y"][:50]
        assert np.isfinite(x_sample).all(), f"{path}: NaN/Inf found in X_gmi sample"
        assert np.isfinite(y_sample).any(), f"{path}: Y sample entirely non-finite"
print("H5 sanity check passed.", flush=True)
PYEOF

echo "--- Step 3: deriving gap/loss masks for 240px H5 files ---"
python3 preprocessing/derive_masks_and_stats.py --h5 "$TRAIN_H5" --out "$TRAIN_MASKS"
python3 preprocessing/derive_masks_and_stats.py --h5 "$VAL_H5" --out "$VAL_MASKS"

echo "--- Step 4: sanity-checking derived masks ---"
python3 - "$TRAIN_H5" "$TRAIN_MASKS" "$VAL_H5" "$VAL_MASKS" <<'PYEOF'
import sys, h5py
pairs = [(sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])]
for h5p, mp in pairs:
    with h5py.File(h5p, "r") as f, h5py.File(mp, "r") as fm:
        n = f["X_gmi"].shape[0]
        assert fm["gap_mask_input"].shape[0] == n, f"{mp}: gap_mask_input row count mismatch"
        assert fm["loss_mask"].shape[0] == n, f"{mp}: loss_mask row count mismatch"
        assert fm["input_group_valid"].shape[0] == n, f"{mp}: input_group_valid row count mismatch"
        print(f"{mp}: OK, n={n}", flush=True)
print("Mask sanity check passed.", flush=True)
PYEOF

echo "--- Step 5: confirming existing norm_stats.json (patch-size independent) ---"
ls -la "$NORM_STATS"
python3 -c "import json; s=json.load(open('$NORM_STATS')); print('x_mean len', len(s['x_mean']), 'y_mean len', len(s['y_mean']))"

echo "--- Step 6: confirming base checkpoint architecture matches (82 in_channels, non-static) ---"
python3 -c "
import torch
ckpt = torch.load('$BASE_CKPT', map_location='cpu', weights_only=False)
assert ckpt['in_channels'] == 82, f\"expected 82 in_channels, got {ckpt['in_channels']}\"
assert ckpt['use_static'] == False, 'base checkpoint unexpectedly uses static channels'
print('Base checkpoint OK: epoch', ckpt['epoch'], 'best_val_loss', ckpt['best_val_loss'])
"

echo "--- Step 7: smoke test on GPU1 (5 train batches, 2 val batches, confirms no shape/OOM crash) ---"
rm -rf "$SMOKE_DIR"
CUDA_VISIBLE_DEVICES=1 python3 train.py \
    --train-h5 "$TRAIN_H5" --val-h5 "$VAL_H5" \
    --train-masks-h5 "$TRAIN_MASKS" --val-masks-h5 "$VAL_MASKS" \
    --norm-stats "$NORM_STATS" \
    --in-memory --load-workers 4 \
    --loss masked_weighted_mse --gap-weight 4.0 \
    --batch-size 48 --val-batch-size 48 \
    --epochs 1 --max-train-batches 5 --max-val-batches 2 \
    --init-weights "$BASE_CKPT" \
    --lr 2e-4 \
    --save-dir "$SMOKE_DIR" \
    --log-every 1
echo "Smoke test passed at $(date)."
rm -rf "$SMOKE_DIR"

echo "--- Step 8: launching real 240px fine-tuning run on GPU1 ---"
exec env CUDA_VISIBLE_DEVICES=1 python3 train.py \
    --train-h5 "$TRAIN_H5" --val-h5 "$VAL_H5" \
    --train-masks-h5 "$TRAIN_MASKS" --val-masks-h5 "$VAL_MASKS" \
    --norm-stats "$NORM_STATS" \
    --in-memory --load-workers 4 \
    --loss masked_weighted_mse --gap-weight 4.0 \
    --batch-size 48 --val-batch-size 48 \
    --epochs 40 --val-every 1 \
    --init-weights "$BASE_CKPT" \
    --lr 2e-4 --scheduler-patience 4 --scheduler-factor 0.5 --min-lr 1e-6 \
    --early-stop-patience 10 \
    --save-dir "$SAVE_DIR" \
    --log-every 100
