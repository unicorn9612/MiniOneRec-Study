import json
import hashlib
import sys
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import faiss

# ==============================
# 1. 实验路径与参数
# ==============================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rq.rqkmeans_faiss import (
    get_rq_codebooks,
    encode_with_rq
)

DATASET = "Industrial_and_Scientific"
N = 3686
D = 2560
L = 3
K = 256

faiss.omp_set_num_threads(4)

OUT = ROOT / "study_outputs" / "day17"

SCRATCH = OUT / "scratch" / DATASET

EMB_PATH = (
    ROOT / "data" / "Amazon" / "index"
    / f"{DATASET}.emb-qwen-td.npy"
)

JSON_PATH = (
    SCRATCH / f"{DATASET}.faiss-rq.index.json"
)

MODEL_PATH = (
    SCRATCH / f"{DATASET}.faiss-rq.index.faiss"
)

OUT.mkdir(parents=True, exist_ok=True)

# ==============================
# 2. 加载商品向量和量化模型
# ==============================

x = np.load(EMB_PATH).astype(np.float32)

assert x.shape == (N, D)
assert np.isfinite(x).all()

index = faiss.read_index(str(MODEL_PATH))

assert index.is_trained
assert index.rq.M == L

rq = index.rq

codebooks = get_rq_codebooks(rq)

assert codebooks.shape == (L, K, D)
assert np.isfinite(codebooks).all()

print("Model reload: PASSED")
print("Embedding shape:", x.shape)
print("Codebooks shape:", codebooks.shape)

# ==============================
# 3. 提取原始整数编码
# ==============================

with open(JSON_PATH, encoding="utf-8") as f:
    sid_map = json.load(f)

assert set(sid_map) == set(map(str, range(N)))

codes = np.array(
    [
        [
            int(token.split("_")[1].rstrip(">"))
            for token in sid_map[str(i)]
        ]
        for i in range(N)
    ],
    dtype=np.int32
)

assert codes.shape == (N, L)
assert codes.min() >= 0
assert codes.max() < K

# 重新编码，验证保存模型与JSON一致
reencoded = encode_with_rq(rq, x, K)

consistent = np.array_equal(codes, reencoded)

print("Re-encoding consistency:", consistent)

assert consistent, "Saved SID and model mismatch"

np.save(OUT / "rqkmeans_codes.npy", codes)
np.save(OUT / "rqkmeans_codebooks.npy", codebooks)

shutil.copy2(
    JSON_PATH,
    OUT / "rqkmeans.index.json"
)

# ==============================
# 4. 完整SID碰撞统计
# ==============================

counter = Counter(map(tuple, codes))

unique_count = len(counter)

duplicates = [
    v for v in counter.values()
    if v > 1
]

duplicate_groups = len(duplicates)
duplicate_excess = N - unique_count
affected_items = sum(duplicates)

collision_rate = duplicate_excess / N

max_group_size = max(counter.values())

assert affected_items == (
    duplicate_excess + duplicate_groups
)

print("\n=== Collision Statistics ===")
print("Total items:", N)
print("Unique SID:", unique_count)
print("Duplicate groups:", duplicate_groups)
print("Duplicate excess:", duplicate_excess)
print("Affected items:", affected_items)
print("Maximum group size:", max_group_size)
print("Collision rate:", collision_rate)

# ==============================
# 5. 各层编码频率及利用率
# ==============================

level_rows = []
frequency_rows = []

for l in range(L):

    counts = np.bincount(
        codes[:, l], minlength=K
    )

    used = int(np.count_nonzero(counts))

    p = counts[counts > 0] / N

    entropy = -np.sum(p * np.log2(p))

    normalized_entropy = entropy / np.log2(K)

    level_rows.append({
        "level": l + 1,
        "capacity": K,
        "used_codes": used,
        "utilization": used / K,
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "mean_cluster_size": float(counts.mean()),
        "std_cluster_size": float(counts.std()),
        "cv_cluster_size": float(
            counts.std() / counts.mean()
        ),
        "normalized_entropy": float(
            normalized_entropy
        )
    })

    for code_id, count in enumerate(counts):
        frequency_rows.append({
            "level": l + 1,
            "code_id": code_id,
            "count": int(count)
        })

level_df = pd.DataFrame(level_rows)

level_df.to_csv(
    OUT / "rqkmeans_level_metrics.csv",
    index=False
)

pd.DataFrame(frequency_rows).to_csv(
    OUT / "rqkmeans_code_frequency.csv",
    index=False
)

print("\n=== Level Statistics ===")
print(level_df.to_string(index=False))

# ==============================
# 6. 残差与重建误差
# ==============================

residual = x.copy()

initial_mse = float(
    np.mean(residual ** 2, dtype=np.float64)
)

previous_mse = initial_mse

mse_rows = []

for l in range(L):

    residual -= codebooks[l][codes[:, l]]

    mse = float(
        np.mean(residual ** 2, dtype=np.float64)
    )

    mse_rows.append({
        "level": l + 1,
        "mse_before": previous_mse,
        "mse_after": mse,
        "relative_reduction": (
            1 - mse / previous_mse
        ),
        "cumulative_reduction": (
            1 - mse / initial_mse
        )
    })

    previous_mse = mse

recon = x - residual

item_mse = np.mean(
    residual ** 2,
    axis=1,
    dtype=np.float64
)

final_mse = float(item_mse.mean())

# 与 FAISS 自带的解码结果核对
packed_codes = rq.compute_codes(x)
faiss_recon = rq.decode(packed_codes)

recon_consistent = np.allclose(
    recon, faiss_recon,
    atol=1e-5,
    rtol=1e-5
)

assert recon_consistent

pd.DataFrame(mse_rows).to_csv(
    OUT / "rqkmeans_residual_mse.csv",
    index=False
)

pd.DataFrame({
    "item_id": np.arange(N),
    "reconstruction_mse": item_mse
}).to_csv(
    OUT / "rqkmeans_item_mse.csv",
    index=False
)

print("\n=== Reconstruction Statistics ===")

print(pd.DataFrame(mse_rows).to_string(index=False))

print("Initial MSE:", initial_mse)
print("Final MSE:", final_mse)
print("FAISS reconstruction consistency:",
      recon_consistent)

# ==============================
# 7. 汇总质量指标
# ==============================

quality = {
    "method": "FAISS_RQ",
    "total_items": N,
    "embedding_dim": D,
    "num_levels": L,
    "codebook_size": K,
    "coverage": len(sid_map) / N,
    "valid_sid_ratio": 1.0,
    "unique_raw_sid": unique_count,
    "duplicate_groups": duplicate_groups,
    "duplicate_excess": duplicate_excess,
    "affected_items": affected_items,
    "affected_item_ratio": affected_items / N,
    "max_group_size": max_group_size,
    "raw_collision_rate": collision_rate,
    "final_collision_rate": collision_rate,
    "mean_sid_length": L,
    "level1_utilization": level_rows[0]["utilization"],
    "level2_utilization": level_rows[1]["utilization"],
    "level3_utilization": level_rows[2]["utilization"],
    "initial_mse": initial_mse,
    "reconstruction_mse": final_mse
}

pd.DataFrame([quality]).to_csv(
    OUT / "rqkmeans_quality.csv",
    index=False
)

# ==============================
# 8. 保存实验配置
# ==============================

config = {
    "dataset": DATASET,
    "method": "FAISS ResidualQuantizer",
    "num_items": N,
    "embedding_dim": D,
    "num_levels": L,
    "codebook_size": K,
    "nbits": 8,
    "max_beam_size": int(rq.max_beam_size),
    "uniform_mapping": False,
    "random_seed": "FAISS internal default",
    "omp_threads": 4,
    "device": "CPU",
    "faiss_version": faiss.__version__,
    "numpy_version": np.__version__,
    "embedding_path": str(
        EMB_PATH.relative_to(ROOT)
    ),
    "embedding_sha256": hashlib.sha256(
        EMB_PATH.read_bytes()
    ).hexdigest(),
    "training_dtype": "float32",
    "reencoding_consistent": bool(consistent),
    "reconstruction_consistent": bool(
        recon_consistent
    )
}

with open(
    OUT / "rqkmeans_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        config, f,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 50)
print("DAY17 QUALITY ANALYSIS PASSED")
print("Results saved to:", OUT)
print("=" * 50)
