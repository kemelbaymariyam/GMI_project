#!/bin/bash
set -e -o pipefail
source /lustre/home/mariyam/miniconda3/etc/profile.d/conda.sh
conda activate gmi_torch_new
cd /lustre/home/mariyam/GMI_project

echo "=== [$(date)] Ablation orchestrator started ==="
echo "--- Step 1: waiting for all 3 training runs to finish ---"
for pattern in "checkpoints_ablation_0_baseline" "checkpoints_ablation_1_norm" "checkpoints_ablation_2_mask_uniform"; do
    while pgrep -f "$pattern" > /dev/null; do
        sleep 30
    done
    echo "  run matching '$pattern' exited at $(date)"
done
sleep 5

echo "--- Step 2: sanity-checking each run actually produced a best_unet.pt ---"
for d in checkpoints_ablation_0_baseline checkpoints_ablation_1_norm checkpoints_ablation_2_mask_uniform; do
    if [ ! -f "$d/best_unet.pt" ]; then
        echo "FATAL: $d/best_unet.pt missing -- run must have failed before any validation epoch"
        exit 1
    fi
    echo "  $d/best_unet.pt OK ($(stat -c%s "$d/best_unet.pt") bytes)"
done

echo "--- Step 3: running the 4-way ablation comparison ---"
CUDA_VISIBLE_DEVICES=3 python3 /tmp/claude-1131/-home-mariyam/03c62554-535b-4014-8071-28f7edb985b8/scratchpad/eval_ablation.py

echo "=== [$(date)] Ablation orchestrator done ==="
