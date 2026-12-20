import sys, time, json
import numpy as np
import torch
sys.path.insert(0, "/lustre/home/mariyam/GMI_project/experiments_convnextv2")
from pathlib import Path
from train_config2_convnextv2 import (StreamingH5Batches, DATA_ROOT, N_OFFSETS,
                                       masked_mse_loss, eval_rmse_kelvin)
from model_convnextv2unet import ConvNeXtV2UNet

norm_stats = json.loads((DATA_ROOT / "norm_stats_config1b.json").read_text())
x_mean13 = np.asarray(norm_stats["x_mean"], dtype=np.float32)
x_std13 = np.asarray(norm_stats["x_std"], dtype=np.float32)
x_mean65 = np.tile(x_mean13, N_OFFSETS).reshape(1, -1, 1, 1)
x_std65 = np.tile(x_std13, N_OFFSETS).reshape(1, -1, 1, 1)
y_mean13_np = np.asarray(norm_stats["y_mean"], dtype=np.float32).reshape(1, -1, 1, 1)
y_std13_np = np.asarray(norm_stats["y_std"], dtype=np.float32).reshape(1, -1, 1, 1)

dev = torch.device("cuda:0")
model = ConvNeXtV2UNet(in_channels=70, out_channels=13).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
y_mean13 = torch.tensor(y_mean13_np, dtype=torch.float32, device=dev)
y_std13 = torch.tensor(y_std13_np, dtype=torch.float32, device=dev)

val_batches = StreamingH5Batches(
    DATA_ROOT / "val_inpaint_tk2_9k.h5", DATA_ROOT / "val_inpaint_tk2_9k_masks.h5",
    48, x_mean65, x_std65, y_mean13_np, y_std13_np, n_read_workers=4, max_batches=8,
)
print("n:", val_batches.n, "batches/epoch:", len(val_batches))
t0 = time.time()
for i, (x, y, lm) in enumerate(val_batches):
    x = x.to(dev); y = y.to(dev); lm = lm.to(dev)
    opt.zero_grad(set_to_none=True)
    pred = model(x)
    loss = masked_mse_loss(pred, y, lm)
    loss.backward()
    opt.step()
    rmse = eval_rmse_kelvin(pred, y, lm, y_mean13, y_std13)
    print(i, "x", tuple(x.shape), "loss", loss.item(), "rmse_K", rmse, "lm_frac", lm.mean().item())
print("8 batches (train step + eval) in", time.time() - t0, "s")
print("peak mem GB:", torch.cuda.max_memory_allocated() / 1e9)
