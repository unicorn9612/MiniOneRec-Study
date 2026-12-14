import json
import hashlib
from pathlib import Path

import numpy as np


# ==============================
# 1. 实验配置
# ==============================

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data" / "Amazon" / "index"
    / "Industrial_and_Scientific.emb-qwen-td.npy"
)

OUT = ROOT / "study_outputs" / "day19"
SCRATCH = OUT / "scratch"

OUT.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

SEED = 2024

N = 3686
D = 2560

SMOKE_SIZE = 512
PILOT_SIZE = 2048

EXPECTED_HASH = (
    "91a1c875e4b009f3a07b5febf00c2ef62"
    "a3813a55cfe873b825e18e32df1dd0b"
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==============================
# 2. 原始数据完整性检查
# ==============================

assert SOURCE.is_file(), "Embedding file missing"

source_hash = sha256(SOURCE)

assert source_hash == EXPECTED_HASH

x = np.load(SOURCE)

assert x.shape == (N, D)
assert np.isfinite(x).all()

assert not np.any(
    np.all(x == 0, axis=1)
)

print("=" * 60)
print("DAY19 RQ-VAE Data Preparation")
print("=" * 60)

print("Source:", SOURCE)
print("Original shape:", x.shape)
print("Original dtype:", x.dtype)
print("SHA256 verification: PASSED")
print("NaN / Inf / zero-vector checks: PASSED")


# ==============================
# 3. 固定种子抽取商品
# ==============================

rng = np.random.default_rng(SEED)

sampled_ids = rng.choice(
    N,
    size=PILOT_SIZE,
    replace=False
)

smoke_ids = np.sort(
    sampled_ids[:SMOKE_SIZE]
)

pilot_ids = np.sort(sampled_ids)

unseen_ids = np.setdiff1d(
    np.arange(N),
    pilot_ids
)


# ==============================
# 4. 验证商品集合关系
# ==============================

assert len(smoke_ids) == SMOKE_SIZE
assert len(pilot_ids) == PILOT_SIZE
assert len(unseen_ids) == N - PILOT_SIZE

assert len(np.unique(smoke_ids)) == SMOKE_SIZE

assert len(np.unique(pilot_ids)) == PILOT_SIZE

assert np.isin(
    smoke_ids, pilot_ids
).all()

assert len(
    np.intersect1d(pilot_ids, unseen_ids)
) == 0

assert np.array_equal(
    np.union1d(pilot_ids, unseen_ids),
    np.arange(N)
)

print("\n=== Item Set Verification ===")

print("CPU smoke items:", len(smoke_ids))
print("GPU pilot items:", len(pilot_ids))
print("Unseen items:", len(unseen_ids))

print("Smoke subset of pilot: PASSED")
print("Pilot/unseen intersection: 0")
print("Full catalog coverage: PASSED")


# ==============================
# 5. 构建训练数据
# ==============================

smoke_x = x[smoke_ids].astype(np.float32)

pilot_x = x[pilot_ids].astype(np.float32)

assert smoke_x.shape == (SMOKE_SIZE, D)

assert pilot_x.shape == (PILOT_SIZE, D)

assert np.isfinite(smoke_x).all()
assert np.isfinite(pilot_x).all()


# ==============================
# 6. 保存训练向量及商品ID
# ==============================

smoke_path = SCRATCH / "day19_cpu_smoke.npy"

pilot_path = SCRATCH / "day19_train_subset.npy"

np.save(smoke_path, smoke_x)
np.save(pilot_path, pilot_x)

np.save(
    OUT / "smoke_item_ids.npy",
    smoke_ids
)

np.save(
    OUT / "train_item_ids.npy",
    pilot_ids
)

np.save(
    OUT / "unseen_item_ids.npy",
    unseen_ids
)

print("\n=== Dataset Statistics ===")

print("CPU smoke shape:", smoke_x.shape)
print("CPU smoke dtype:", smoke_x.dtype)

print("GPU pilot shape:", pilot_x.shape)
print("GPU pilot dtype:", pilot_x.dtype)


# ==============================
# 7. 重新加载并验证数据对齐
# ==============================

saved_smoke = np.load(smoke_path)

saved_pilot = np.load(pilot_path)

assert np.array_equal(
    saved_smoke,
    x[smoke_ids].astype(np.float32)
)

assert np.array_equal(
    saved_pilot,
    x[pilot_ids].astype(np.float32)
)

assert sha256(SOURCE) == EXPECTED_HASH

print("\nReload and alignment checks: PASSED")
print("Original embedding protection: PASSED")


# ==============================
# 8. 保存实验数据配置
# ==============================

config = {
    "dataset": "Industrial_and_Scientific",
    "source_path": str(SOURCE),
    "source_sha256": source_hash,
    "source_dtype": str(x.dtype),
    "total_items": N,
    "embedding_dim": D,
    "sampling_seed": SEED,
    "sampling_method": (
        "Uniform random sampling without replacement"
    ),
    "smoke_items": SMOKE_SIZE,
    "pilot_items": PILOT_SIZE,
    "unseen_items": len(unseen_ids),
    "training_dtype": "float32",
    "smoke_is_subset_of_pilot": True,
    "item_ids_sorted": True,
    "smoke_sha256": sha256(smoke_path),
    "pilot_sha256": sha256(pilot_path),
    "train_item_ids_sha256": sha256(
        OUT / "train_item_ids.npy"
    ),
    "validation_passed": True
}

with open(
    OUT / "data_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 60)
print("DAY19 DATA PREPARATION PASSED")
print("Results saved to:", OUT)
print("=" * 60)