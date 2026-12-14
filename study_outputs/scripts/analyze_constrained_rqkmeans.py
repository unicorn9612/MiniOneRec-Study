
import json
import hashlib
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from importlib.metadata import version

# ==============================
# 1. 实验路径及参数
# ==============================

ROOT = Path(__file__).resolve().parents[2]
DATASET = "Industrial_and_Scientific"

N = 3686
D = 2560
L = 3
K = 256

OUT = ROOT / "study_outputs" / "day18"
SCRATCH = OUT / "scratch"

ORIGINAL = ROOT / "data" / "Amazon" / "index"

EMB_PATH = SCRATCH / f"{DATASET}.emb-qwen-td.npy"
CODES_PATH = SCRATCH / f"{DATASET}.codes_constrained.npy"
CB_PATH = SCRATCH / f"{DATASET}.codebooks_constrained.npz"
JSON_PATH = SCRATCH / f"{DATASET}.index.json"

EXPECTED_HASH = (
    "91a1c875e4b009f3a07b5febf00c2ef62"
    "a3813a55cfe873b825e18e32df1dd0b"
)

BASELINE_HASH = (
    "53f1aefbe8b8aa774326c122606c6525300"
    "c5a325e7b78817739d465aeb335f8"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ==============================
# 2. 文件完整性检查
# ==============================

for path in [EMB_PATH, CODES_PATH, CB_PATH, JSON_PATH]:
    assert path.is_file(), f"Missing file: {path}"

assert sha256(EMB_PATH) == EXPECTED_HASH

assert sha256(
    ORIGINAL / EMB_PATH.name
) == EXPECTED_HASH

assert sha256(
    ORIGINAL / JSON_PATH.name
) == BASELINE_HASH

print("Original data protection: PASSED")
print("Embedding SHA256: PASSED")

x = np.load(EMB_PATH).astype(np.float32)
codes = np.load(CODES_PATH)

with np.load(CB_PATH) as cb:
    codebooks = np.stack(
        [cb[f"codebook_{i}"] for i in range(L)]
    )

with open(JSON_PATH, encoding="utf-8") as f:
    sid_map = json.load(f)

assert x.shape == (N, D)
assert codes.shape == (N, L)
assert codebooks.shape == (L, K, D)
assert np.issubdtype(codes.dtype, np.integer)

assert np.isfinite(x).all()
assert np.isfinite(codebooks).all()

assert codes.min() >= 0
assert codes.max() < K

assert set(sid_map) == set(map(str, range(N)))

print("Embedding shape:", x.shape)
print("Codes shape:", codes.shape)
print("Codebooks shape:", codebooks.shape)
print("Item ID coverage: PASSED")

# ==============================
# 3. 原始SID碰撞统计
# ==============================

raw_counter = Counter(map(tuple, codes))

unique_raw = len(raw_counter)

duplicates = [
    v for v in raw_counter.values()
    if v > 1
]

duplicate_groups = len(duplicates)
duplicate_excess = N - unique_raw
affected_items = sum(duplicates)

max_group_size = max(raw_counter.values())

raw_collision_rate = duplicate_excess / N

assert affected_items == (
    duplicate_excess + duplicate_groups
)

print("\n=== Raw Collision Statistics ===")
print("Total items:", N)
print("Unique raw SID:", unique_raw)
print("Duplicate groups:", duplicate_groups)
print("Duplicate excess:", duplicate_excess)
print("Affected items:", affected_items)
print("Maximum group size:", max_group_size)
print("Raw collision rate:", raw_collision_rate)

# ==============================
# 4. 最终SID及去重正确性检查
# ==============================

group_rank = Counter()
length_counter = Counter()
valid_items = 0

for item_id in range(N):

    raw = tuple(codes[item_id])

    expected = [
        f"<{chr(97 + l)}_{int(raw[l]) + 1}>"
        for l in range(L)
    ]

    if raw_counter[raw] > 1:
        group_rank[raw] += 1
        expected.append(
            f"<d_{group_rank[raw]}>"
        )

    actual = sid_map[str(item_id)]

    if actual == expected:
        valid_items += 1

    length_counter[len(actual)] += 1

assert valid_items == N, "SID mapping mismatch"

final_counter = Counter(
    tuple(v) for v in sid_map.values()
)

unique_final = len(final_counter)

final_collision_rate = 1 - unique_final / N

assert unique_final == N

assert length_counter[4] == affected_items

mean_sid_length = sum(
    k * v for k, v in length_counter.items()
) / N

print("\n=== Final SID Statistics ===")
print("Unique final SID:", unique_final)
print("Final collision rate:", final_collision_rate)
print("SID lengths:", dict(length_counter))
print("Mean SID length:", mean_sid_length)
print("Deduplication verification: PASSED")

# ==============================
# 5. 各层码本分布分析
# ==============================

level_rows = []
frequency_rows = []

min_size = max(1, N // K - 1)
max_size = N // K + 1

for l in range(L):

    counts = np.bincount(
        codes[:, l], minlength=K
    )

    assert counts.min() >= min_size
    assert counts.max() <= max_size

    used = int(np.count_nonzero(counts))

    p = counts[counts > 0] / N

    entropy = -np.sum(p * np.log2(p))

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
            entropy / np.log2(K)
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
    OUT / "constrained_level_metrics.csv",
    index=False
)

pd.DataFrame(frequency_rows).to_csv(
    OUT / "constrained_code_frequency.csv",
    index=False
)

print("\n=== Level Statistics ===")
print(level_df.to_string(index=False))
print("Capacity constraints: PASSED")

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

item_mse = np.mean(
    residual ** 2,
    axis=1,
    dtype=np.float64
)

final_mse = float(item_mse.mean())

# 与作者日志中的重建误差核对
assert np.isclose(
    final_mse, 0.227343,
    atol=1e-6,
    rtol=0
)

pd.DataFrame(mse_rows).to_csv(
    OUT / "constrained_residual_mse.csv",
    index=False
)

pd.DataFrame({
    "item_id": np.arange(N),
    "reconstruction_mse": item_mse
}).to_csv(
    OUT / "constrained_item_mse.csv",
    index=False
)

print("\n=== Reconstruction Statistics ===")
print(pd.DataFrame(mse_rows).to_string(index=False))

print("Initial MSE:", initial_mse)
print("Final MSE:", final_mse)
print("MSE matches training log: PASSED")

# ==============================
# 7. 汇总质量评价指标
# ==============================

quality = {
    "method": "Constrained_RQ",
    "total_items": N,
    "embedding_dim": D,
    "num_levels": L,
    "codebook_size": K,
    "coverage": len(sid_map) / N,
    "valid_sid_ratio": valid_items / N,
    "unique_raw_sid": unique_raw,
    "unique_final_sid": unique_final,
    "duplicate_groups": duplicate_groups,
    "duplicate_excess": duplicate_excess,
    "affected_items": affected_items,
    "affected_item_ratio": affected_items / N,
    "max_group_size": max_group_size,
    "raw_collision_rate": raw_collision_rate,
    "final_collision_rate": final_collision_rate,
    "mean_sid_length": mean_sid_length,
    "level1_utilization": level_rows[0]["utilization"],
    "level2_utilization": level_rows[1]["utilization"],
    "level3_utilization": level_rows[2]["utilization"],
    "initial_mse": initial_mse,
    "reconstruction_mse": final_mse
}

pd.DataFrame([quality]).to_csv(
    OUT / "constrained_sid_metrics.csv",
    index=False
)

# ==============================
# 8. 保存核心实验成果
# ==============================

shutil.copy2(
    CODES_PATH,
    OUT / "constrained_codes.npy"
)

shutil.copy2(
    CB_PATH,
    OUT / "constrained_codebooks.npz"
)

shutil.copy2(
    JSON_PATH,
    OUT / "constrained_index.json"
)

config = {
    "dataset": DATASET,
    "method": "Constrained RQ-KMeans",
    "num_items": N,
    "embedding_dim": D,
    "num_levels": L,
    "codebook_size": K,
    "min_cluster_size": min_size,
    "max_cluster_size": max_size,
    "max_iter": 100,
    "tol": 1e-4,
    "random_seed": 42,
    "n_init": 3,
    "n_jobs": 1,
    "omp_threads": 2,
    "device": "CPU",
    "training_dtype": "float32",
    "embedding_sha256": sha256(EMB_PATH),
    "numpy_version": np.__version__,
    "polars_version": version("polars"),
    "k_means_constrained_version": version(
        "k-means-constrained"
    ),
    "training_time_seconds": 113.60,
    "token_offset": 1,
    "deduplication": "Ordinal rank suffix",
    "author_script_exit_success": False,
    "author_script_error": (
        "Polars GroupBy.count removed in v2.0 "
        "during final duplicate statistics"
    ),
    "independent_validation_passed": True
}

with open(
    OUT / "constrained_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config, f,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 50)
print("DAY18 QUALITY ANALYSIS PASSED")
print("Results saved to:", OUT)
print("=" * 50)
