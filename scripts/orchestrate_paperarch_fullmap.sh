#!/bin/bash
set -e -o pipefail
source /lustre/home/mariyam/miniconda3/etc/profile.d/conda.sh
conda activate gmi_torch_new
cd /lustre/home/mariyam/GMI_project

echo "=== [$(date)] Paper-architecture full-map orchestrator started ==="
echo "--- Step 1: waiting for config 4b training to finish ---"
while pgrep -f "checkpoints_ablation_4b_paper_full" > /dev/null; do
    sleep 30
done
sleep 5
echo "  4b training exited at $(date)"

if [ ! -f checkpoints_ablation_4b_paper_full/best_unet.pt ]; then
    echo "FATAL: checkpoints_ablation_4b_paper_full/best_unet.pt missing"
    exit 1
fi
echo "  best_unet.pt confirmed present"

echo "--- Step 2: patch-level eval for 4a and 4b (8000-patch sample) ---"
CUDA_VISIBLE_DEVICES=1 python3 /tmp/claude-1131/-home-mariyam/03c62554-535b-4014-8071-28f7edb985b8/scratchpad/eval_patch_4a_4b.py

echo "--- Step 3: full-map inference test for 4a and 4b (held-out day 2016-02-18) ---"
CUDA_VISIBLE_DEVICES=1 python3 /tmp/claude-1131/-home-mariyam/03c62554-535b-4014-8071-28f7edb985b8/scratchpad/fullmap_test_paperarch.py

echo "--- Step 4: final combined patch-vs-fullmap comparison ---"
python3 - <<'PYEOF'
import json
patch = json.load(open("/tmp/claude-1131/-home-mariyam/03c62554-535b-4014-8071-28f7edb985b8/scratchpad/patch_4a_4b_results.json"))
fullmap = json.load(open("/tmp/claude-1131/-home-mariyam/03c62554-535b-4014-8071-28f7edb985b8/scratchpad/fullmap_paperarch_results.json"))

print()
print(f"{'Config':30s} {'Patch gap':>10s} {'Patch easy':>11s} {'Fullmap gap':>12s} {'Fullmap easy':>13s} {'Gap degr.':>10s} {'Easy degr.':>11s}")
for key, name in [("4a", "4a: paper-arch, baseline"), ("4b", "4b: paper-arch, full")]:
    p = patch[key]; fm = fullmap[key]
    gap_degr = 100*(fm["fullmap_gap"]-p["patch_gap"])/p["patch_gap"]
    easy_degr = 100*(fm["fullmap_easy"]-p["patch_easy"])/p["patch_easy"]
    print(f"{name:30s} {p['patch_gap']:10.3f} {p['patch_easy']:11.3f} {fm['fullmap_gap']:12.3f} {fm['fullmap_easy']:13.3f} {gap_degr:9.1f}% {easy_degr:10.1f}%")

print()
print("Reference (140px-RF architecture, from earlier this project):")
print(f"{'pre-240px-finetune':30s} {'4.37':>10s} {'4.07':>11s} {'4.92':>12s} {'4.32':>13s} {'+12.6%':>10s} {'+6.1%':>11s}")
print(f"{'240px-finetuned':30s} {'4.16':>10s} {'3.98':>11s} {'4.25':>12s} {'3.90':>13s} {'+2.2%':>10s} {'-2.2%':>11s}")
PYEOF

echo "=== [$(date)] Paper-architecture full-map orchestrator done ==="
