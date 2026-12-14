import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "rq"))

from models.rqvae import RQVAE

assert torch.cuda.is_available()

torch.manual_seed(2024)

model = RQVAE(
    in_dim=2560,
    num_emb_list=[256, 256, 256],
    e_dim=32,
    layers=[2048, 1024, 512, 256, 128, 64],
    dropout_prob=0.0,
    bn=False,
    loss_type="mse",
    quant_loss_weight=1.0,
    beta=0.25,
    kmeans_init=True,
    kmeans_iters=100,
    sk_epsilons=[0.0, 0.0, 0.0],
    sk_iters=50
)

# 模拟作者的操作顺序：
# 先创建优化器，再迁移模型

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0
)

model = model.to("cuda:0")

model_ids = {
    id(p) for p in model.parameters()
}

optimizer_ids = {
    id(p)
    for group in optimizer.param_groups
    for p in group["params"]
}

model_devices = {
    str(p.device)
    for p in model.parameters()
}

optimizer_devices = {
    str(p.device)
    for group in optimizer.param_groups
    for p in group["params"]
}

print("=" * 60)
print("GPU Optimizer Reference Check")
print("=" * 60)

print("Model parameter tensors:", len(model_ids))
print("Optimizer parameter tensors:", len(optimizer_ids))

print("Model devices:", model_devices)
print("Optimizer devices:", optimizer_devices)

print(
    "Parameter references matched:",
    model_ids == optimizer_ids
)

if (
    model_ids == optimizer_ids
    and model_devices == {"cuda:0"}
    and optimizer_devices == {"cuda:0"}
):
    print("GPU OPTIMIZER CHECK PASSED")
else:
    print("GPU OPTIMIZER CHECK FAILED")
    sys.exit(1)