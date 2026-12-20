import sys, time, json
import numpy as np
sys.path.insert(0, "/lustre/home/mariyam/GMI_project/experiments_convnextv2")
from pathlib import Path
from train_config2_convnextv2 import StreamingH5Batches, DATA_ROOT, N_OFFSETS

norm_stats = json.loads((DATA_ROOT / "norm_stats_config1b.json").read_text())
x_mean13 = np.asarray(norm_stats["x_mean"], dtype=np.float32)
x_std13 = np.asarray(norm_stats["x_std"], dtype=np.float32)
x_mean65 = np.tile(x_mean13, N_OFFSETS).reshape(1, -1, 1, 1)
x_std65 = np.tile(x_std13, N_OFFSETS).reshape(1, -1, 1, 1)
y_mean13 = np.asarray(norm_stats["y_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
y_std13 = np.asarray(norm_stats["y_std"], dtype=np.float32).reshape(1, -1, 1, 1)

val_batches = StreamingH5Batches(
    DATA_ROOT / "val_inpaint_tk2_9k.h5", DATA_ROOT / "val_inpaint_tk2_9k_masks.h5",
    48, x_mean65, x_std65, y_mean13, y_std13, n_read_workers=4, max_batches=10,
)
print("n:", val_batches.n, "batches/epoch:", len(val_batches))
t0 = time.time()
for i, (x, y, lm, obs) in enumerate(val_batches):
    print(i, "x", x.shape, x.dtype, "y", y.shape, "lm", lm.shape, "obs", obs.shape,
          "x finite frac", float(np.isfinite(x.numpy()).mean()),
          "y finite frac", float(np.isfinite(y.numpy()).mean()))
    if i == 0:
        print("  x mean/std:", x.numpy().mean(), x.numpy().std())
        print("  lm unique:", np.unique(lm.numpy()))
print("10 batches in", time.time() - t0, "s")
