import sys, time
sys.path.insert(0, "/lustre/home/mariyam/GMI_project/experiments_convnextv2")
import torch
from model_convnextv2unet import ConvNeXtV2UNet, count_parameters
from train_config2_convnextv2 import masked_weighted_mse_loss

dev = torch.device("cuda:0")
m = ConvNeXtV2UNet(in_channels=69, out_channels=13).to(dev)
print("GPU:", torch.cuda.get_device_name(0))
print("params:", count_parameters(m))
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
x = torch.randn(48, 69, 160, 160, device=dev)
y = torch.randn(48, 13, 160, 160, device=dev)
lm = torch.randint(0, 2, (48, 2, 160, 160), device=dev).float()
obs = torch.randint(0, 2, (48, 2, 160, 160), device=dev).float()
torch.cuda.synchronize(); t0 = time.time()
for i in range(5):
    opt.zero_grad(set_to_none=True)
    out = m(x)
    loss = masked_weighted_mse_loss(out, y, lm, obs)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
print("5 steps:", time.time() - t0, "s")
print("peak mem GB:", torch.cuda.max_memory_allocated() / 1e9)
