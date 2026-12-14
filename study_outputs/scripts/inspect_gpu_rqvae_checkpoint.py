import sys
import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import torch

ROOT = Path("/workspace/MiniOneRec")

sys.path.insert(0, str(ROOT / "rq"))

from models.rqvae import RQVAE


# ==============================
# 1. 实验配置
# ==============================

CKPT_PATH = Path(
    "/workspace/checkpoints/day19_exp_a2/"
    "Dec-14-2026_09-11-06/"
    "best_collision_model.pth"
)

DATA_PATH = Path(
    "/workspace/data/day19/day19_train_subset.npy"
)

OUT = ROOT / "study_outputs" / "day19"

OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")

BATCH_SIZE = 512

assert torch.cuda.is_available()

print("=" * 60)
print("DAY19 GPU RQ-VAE Checkpoint Inspection")
print("=" * 60)


# ==============================
# 2. 加载 Checkpoint
# ==============================

assert CKPT_PATH.is_file()

ckpt = torch.load(
    CKPT_PATH,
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

epoch = int(ckpt["epoch"])

print("\n=== Checkpoint Metadata ===")

print("Checkpoint:", CKPT_PATH)
print("Epoch index:", epoch)
print("Completed epochs:", epoch + 1)
print("Historical best loss:", ckpt["best_loss"])
print("Best collision rate:", ckpt["best_collision_rate"])

assert epoch == 939
assert args.epochs == 1000
assert args.batch_size == 512

print("Checkpoint metadata: PASSED")


# ==============================
# 3. 恢复模型
# ==============================

x = np.load(DATA_PATH).astype(np.float32)

assert x.shape == (2048, 2560)
assert np.isfinite(x).all()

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

model = model.to(DEVICE)
model.eval()

print("\nStrict model loading: PASSED")

num_parameters = sum(
    p.numel() for p in model.parameters()
)

assert num_parameters == 16112032

for name, tensor in model.state_dict().items():

    assert torch.isfinite(tensor).all(), name

print("Model parameters:", num_parameters)
print("Model parameter finiteness: PASSED")


# ==============================
# 4. 验证优化器状态
# ==============================

optimizer_state = ckpt["optimizer"]

steps = []

for state in optimizer_state["state"].values():

    if "step" in state:

        step = state["step"]

        if torch.is_tensor(step):
            step = step.item()

        steps.append(int(step))

expected_steps = (epoch + 1) * 4

assert len(steps) == 31
assert set(steps) == {expected_steps}

learning_rates = [
    group["lr"]
    for group in optimizer_state["param_groups"]
]

print("\n=== Optimizer Statistics ===")

print("Optimizer entries:", len(steps))
print("Expected steps:", expected_steps)
print("Actual steps:", sorted(set(steps)))
print("Saved learning rates:", learning_rates)

print("Optimizer state: PASSED")


# ==============================
# 5. 检查码本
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

print("Codebook shape:", codebooks.shape)

distinct_centers = []

for i in range(3):

    n_unique = len(
        np.unique(codebooks[i], axis=0)
    )

    distinct_centers.append(n_unique)

    print(
        f"Level {i + 1}:",
        "distinct vectors =", n_unique
    )


# ==============================
# 6. 分批重新编码与重建
# ==============================

all_codes = []
all_item_mse = []

quant_loss_sum = 0.0

with torch.no_grad():

    for start in range(0, len(x), BATCH_SIZE):

        batch = torch.from_numpy(
            x[start:start + BATCH_SIZE]
        ).to(DEVICE)

        codes = model.get_indices(
            batch,
            use_sk=False
        )

        reconstructed, rq_loss, forward_codes = model(
            batch,
            use_sk=False
        )

        assert torch.equal(codes, forward_codes)

        assert torch.isfinite(reconstructed).all()
        assert torch.isfinite(rq_loss).all()

        item_mse = (
            (reconstructed - batch) ** 2
        ).mean(dim=1)

        all_codes.append(
            codes.cpu().numpy()
        )

        all_item_mse.append(
            item_mse.cpu().numpy()
        )

        quant_loss_sum += (
            rq_loss.item() * len(batch)
        )

codes = np.concatenate(all_codes, axis=0)

item_mse = np.concatenate(
    all_item_mse,
    axis=0
)

assert codes.shape == (2048, 3)
assert codes.min() >= 0
assert codes.max() < 256
assert np.isfinite(item_mse).all()


# ==============================
# 7. 统计SID质量
# ==============================

counts = Counter(map(tuple, codes))

unique_sid = len(counts)

collision_rate = (
    len(codes) - unique_sid
) / len(codes)

collision_groups = sum(
    v > 1 for v in counts.values()
)

affected_items = sum(
    v for v in counts.values()
    if v > 1
)

max_group_size = max(counts.values())

assert np.isclose(
    collision_rate,
    ckpt["best_collision_rate"],
    atol=1e-8,
    rtol=0
)

print("\n=== SID Quality ===")

print("Total items:", len(codes))
print("Unique SID:", unique_sid)
print("Collision rate:", collision_rate)
print("Collision groups:", collision_groups)
print("Affected items:", affected_items)
print("Maximum group size:", max_group_size)

print("Collision reproduction: PASSED")


# ==============================
# 8. 码本利用率
# ==============================

level_metrics = []

print("\n=== Level Usage ===")

for i in range(3):

    freq = np.bincount(
        codes[:, i],
        minlength=256
    )

    used = int(np.count_nonzero(freq))

    utilization = used / 256

    cv = float(
        freq.std() / freq.mean()
    )

    p = freq[freq > 0] / len(codes)

    entropy = float(
        -(p * np.log(p)).sum()
        / np.log(256)
    )

    result = {
        "level": i + 1,
        "used_codes": used,
        "utilization": utilization,
        "cv": cv,
        "normalized_entropy": entropy
    }

    level_metrics.append(result)

    print(
        f"Level {i + 1}:",
        f"used={used}/256,",
        f"utilization={utilization:.4%},",
        f"CV={cv:.6f},",
        f"entropy={entropy:.6f}"
    )


# ==============================
# 9. 固定模型重建误差
# ==============================

mse = float(item_mse.mean())

mean_quant_loss = (
    quant_loss_sum / len(x)
)

print("\n=== Reconstruction ===")

print("Training-set MSE:", mse)
print("Mean quantization loss:", mean_quant_loss)

print(
    "Item MSE quantiles:",
    np.quantile(
        item_mse,
        [0, 0.25, 0.5, 0.75, 1]
    ).tolist()
)


# ==============================
# 10. 保存验证成果
# ==============================

def file_hash(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


summary = {
    "experiment": "day19_exp_a2",
    "checkpoint": str(CKPT_PATH),
    "checkpoint_sha256": file_hash(CKPT_PATH),
    "training_config": vars(args),
    "epoch_index": epoch,
    "completed_epochs": epoch + 1,
    "optimizer_steps": expected_steps,
    "total_parameters": num_parameters,
    "training_items": len(x),
    "unique_sid": unique_sid,
    "collision_rate": collision_rate,
    "collision_groups": collision_groups,
    "affected_items": affected_items,
    "max_group_size": max_group_size,
    "codebook_shape": list(codebooks.shape),
    "distinct_codebook_vectors": distinct_centers,
    "level_metrics": level_metrics,
    "training_set_mse": mse,
    "mean_quantization_loss": mean_quant_loss,
    "validation_passed": True
}

with open(
    OUT / "gpu_checkpoint_analysis.json",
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
    OUT / "gpu_train_codes.npy",
    codes
)

np.save(
    OUT / "gpu_train_item_mse.npy",
    item_mse
)

np.save(
    OUT / "gpu_codebooks.npy",
    codebooks
)

print("\n" + "=" * 60)
print("GPU CHECKPOINT INSPECTION PASSED")
print("=" * 60)