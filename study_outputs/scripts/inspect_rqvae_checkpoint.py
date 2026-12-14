import sys
import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import torch


# ==============================
# 1. 实验路径
# ==============================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "rq"))

from models.rqvae import RQVAE

OUT = ROOT / "study_outputs" / "day19"

CKPT_DIR = (
    OUT / "scratch"
    / "cpu_smoke_checkpoints"
    / "Dec-14-2026_16-10-51"
)

DATA_PATH = (
    OUT / "scratch"
    / "day19_cpu_smoke.npy"
)

torch.set_num_threads(2)

device = torch.device("cpu")

print("=" * 60)
print("DAY19 CPU Checkpoint Inspection")
print("=" * 60)


# ==============================
# 2. 检查三个 Checkpoint
# ==============================

checkpoint_files = sorted(
    CKPT_DIR.glob("*.pth")
)

assert len(checkpoint_files) == 3

print("\n=== Checkpoint Files ===")

for path in checkpoint_files:

    size_mib = (
        path.stat().st_size / 1024**2
    )

    print(
        path.name,
        f"{size_mib:.2f} MiB"
    )


# ==============================
# 3. 加载主模型
# ==============================

ckpt_path = (
    CKPT_DIR / "best_collision_model.pth"
)

ckpt = torch.load(
    ckpt_path,
    map_location="cpu",
    weights_only=False
)

required_keys = {
    "args",
    "epoch",
    "best_loss",
    "best_collision_rate",
    "state_dict",
    "optimizer"
}

assert required_keys.issubset(ckpt)

args = ckpt["args"]

print("\n=== Checkpoint Metadata ===")

print("Epoch:", ckpt["epoch"])
print("Best loss:", ckpt["best_loss"])
print("Best collision:", ckpt["best_collision_rate"])

print("Checkpoint fields: PASSED")


# ==============================
# 4. 恢复模型结构
# ==============================

x = np.load(DATA_PATH).astype(np.float32)

assert x.shape == (512, 2560)

model = RQVAE(
    in_dim=x.shape[1],
    num_emb_list=args.num_emb_list,
    e_dim=args.e_dim,
    layers=args.layers,
    dropout_prob=args.dropout_prob,
    bn=args.bn,
    loss_type=args.loss_type,
    quant_loss_weight=args.quant_loss_weight,
    beta=args.beta,
    kmeans_init=args.kmeans_init,
    kmeans_iters=args.kmeans_iters,
    sk_epsilons=args.sk_epsilons,
    sk_iters=args.sk_iters
)

model.load_state_dict(
    ckpt["state_dict"],
    strict=True
)

model = model.to(device)

model.eval()

print("\nStrict model loading: PASSED")

num_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("Total model parameters:", num_parameters)

for name, tensor in model.state_dict().items():

    assert torch.isfinite(tensor).all(), name

print("Model parameter finiteness: PASSED")


# ==============================
# 5. 检查优化器状态
# ==============================

optimizer_state = ckpt["optimizer"]

steps = []

for state in optimizer_state["state"].values():

    if "step" in state:

        step = state["step"]

        if torch.is_tensor(step):
            step = step.item()

        steps.append(int(step))

assert len(steps) > 0

assert set(steps) == {1}

learning_rates = [
    group["lr"]
    for group in optimizer_state["param_groups"]
]

assert all(lr > 0 for lr in learning_rates)

print("\n=== Optimizer Statistics ===")

print("Optimizer state entries:", len(steps))
print("Optimizer step values:", sorted(set(steps)))
print("Saved learning rates:", learning_rates)

print("Optimizer update state: PASSED")


# ==============================
# 6. 检查码本
# ==============================

with torch.no_grad():

    codebooks = (
        model.rq.get_codebook()
        .cpu()
        .numpy()
    )

assert codebooks.shape == (3, 256, 32)

assert np.isfinite(codebooks).all()

print("\n=== Codebook Statistics ===")

print("Codebooks shape:", codebooks.shape)

unique_centers = []

for level in range(3):

    cb = codebooks[level]

    count = len(
        np.unique(cb, axis=0)
    )

    unique_centers.append(count)

    print(
        f"Level {level + 1}:",
        "distinct vectors =", count,
        "min =", float(cb.min()),
        "max =", float(cb.max())
    )


# ==============================
# 7. 重新生成SID
# ==============================

data = torch.from_numpy(x)

with torch.no_grad():

    latent = model.encoder(data)

    indices = model.get_indices(
        data,
        use_sk=False
    )

    reconstructed, rq_loss, forward_indices = model(
        data,
        use_sk=False
    )

assert torch.isfinite(latent).all()

assert torch.isfinite(reconstructed).all()

assert torch.isfinite(rq_loss).all()

assert torch.equal(indices, forward_indices)

codes = indices.cpu().numpy()

assert codes.shape == (512, 3)

assert codes.min() >= 0
assert codes.max() < 256

counts = Counter(map(tuple, codes))

unique_sid = len(counts)

collision_rate = (
    len(codes) - unique_sid
) / len(codes)

level_usage = [
    len(np.unique(codes[:, i]))
    for i in range(3)
]

print("\n=== Re-encoding Statistics ===")

print("Codes shape:", codes.shape)
print("Unique SID:", unique_sid)
print("Collision rate:", collision_rate)
print("Maximum group size:", max(counts.values()))

print("Level code usage:", level_usage)

assert np.isclose(
    collision_rate,
    ckpt["best_collision_rate"],
    atol=1e-8,
    rtol=0
)

print("Collision reproduction: PASSED")


# ==============================
# 8. 评价固定模型重建误差
# ==============================

mse = float(
    torch.mean(
        (reconstructed - data) ** 2
    ).item()
)

latent_std = float(
    latent.std(
        dim=0,
        unbiased=False
    ).mean().item()
)

assert np.isfinite(mse)

print("\n=== Reconstruction Statistics ===")

print("Post-update MSE:", mse)
print("Post-update quantization loss:", rq_loss.item())
print("Mean latent feature std:", latent_std)


# ==============================
# 9. 比较三个模型的权重
# ==============================

def state_hash(state_dict):

    h = hashlib.sha256()

    for name, value in sorted(
        state_dict.items()
    ):

        h.update(name.encode("utf-8"))

        h.update(
            value.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    return h.hexdigest()


hashes = {}

reference_hash = state_hash(
    ckpt["state_dict"]
)

for path in checkpoint_files:

    other = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    hashes[path.name] = state_hash(
        other["state_dict"]
    )

    del other

assert all(
    h == reference_hash
    for h in hashes.values()
)

print("\nAll checkpoint weights identical: PASSED")


# ==============================
# 10. 保存验证成果
# ==============================

summary = {
    "experiment": "CPU smoke test",
    "checkpoint": str(ckpt_path),
    "total_items": len(x),
    "total_parameters": num_parameters,
    "epoch": int(ckpt["epoch"]),
    "optimizer_steps": sorted(set(steps)),
    "learning_rates": learning_rates,
    "codebook_shape": list(codebooks.shape),
    "distinct_codebook_vectors": unique_centers,
    "unique_sid": unique_sid,
    "collision_rate": collision_rate,
    "maximum_group_size": max(counts.values()),
    "level_code_usage": level_usage,
    "post_update_reconstruction_mse": mse,
    "post_update_quantization_loss": float(
        rq_loss.item()
    ),
    "mean_latent_feature_std": latent_std,
    "checkpoint_hashes": hashes,
    "validation_passed": True
}

with open(
    OUT / "cpu_checkpoint_analysis.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

np.save(
    OUT / "scratch" / "cpu_smoke_codes.npy",
    codes
)

print("\n" + "=" * 60)
print("CPU CHECKPOINT INSPECTION PASSED")
print("=" * 60)