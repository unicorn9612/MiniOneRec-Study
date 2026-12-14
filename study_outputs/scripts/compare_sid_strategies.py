import json
import hashlib
import re
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# =====================================
# 1. 路径与实验配置
# =====================================

ROOT = Path(__file__).resolve().parents[2]

STUDY = ROOT / "study_outputs"

D17 = STUDY / "day17"
D18 = STUDY / "day18"
D19 = STUDY / "day19"
D20 = STUDY / "day20"
D1718 = STUDY / "day17_18"

OUT = STUDY / "day21"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N = 3686
K = 256

METHODS = [
    "Prebuilt_SID",
    "FAISS_RQ",
    "Constrained_RQ",
    "RQ_VAE"
]

LABELS = [
    "Prebuilt SID",
    "FAISS RQ",
    "Constrained RQ",
    "RQ-VAE"
]

BASELINE = (
    ROOT / "data" / "Amazon" / "index"
    / "Industrial_and_Scientific.index.json"
)

EMBEDDING = (
    ROOT / "data" / "Amazon" / "index"
    / "Industrial_and_Scientific.emb-qwen-td.npy"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300
})


# =====================================
# 2. 通用辅助函数
# =====================================

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def ordered_sid_rows(mapping):

    assert set(mapping) == {
        str(i) for i in range(N)
    }

    rows = [
        mapping[str(i)]
        for i in range(N)
    ]

    assert all(
        isinstance(row, list)
        for row in rows
    )

    return rows


def collision_metrics(rows):

    counts = Counter(
        tuple(row) for row in rows
    )

    n = len(rows)
    u = len(counts)

    affected = sum(
        v for v in counts.values()
        if v > 1
    )

    return {
        "total_items": n,
        "unique_sid": u,
        "duplicate_excess": n - u,
        "collision_rate": (n - u) / n,
        "collision_groups": sum(
            v > 1 for v in counts.values()
        ),
        "affected_items": affected,
        "affected_rate": affected / n,
        "max_group_size": max(counts.values())
    }


def validate_codes(codes):

    assert codes.shape == (N, 3)

    assert np.issubdtype(
        codes.dtype, np.integer
    )

    assert codes.min() >= 0
    assert codes.max() < K


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIG / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 3. 原始数据保护
# =====================================

assert sha256(EMBEDDING) == (
    "91a1c875e4b009f3a07b5febf00c2ef62"
    "a3813a55cfe873b825e18e32df1dd0b"
)

assert sha256(BASELINE) == (
    "53f1aefbe8b8aa774326c122606c65253"
    "00c5a325e7b78817739d465aeb335f8"
)

print("Original data hashes: PASSED")


# =====================================
# 4. 加载各策略真实实验数据
# =====================================

old_summary = pd.read_csv(
    D1718 / "strategy_comparison.csv"
).set_index("method")

rqvae_summary = pd.read_csv(
    D20 / "rqvae_sid_metrics.csv"
).set_index("stage")

baseline_rows = ordered_sid_rows(
    read_json(BASELINE)
)

faiss_rows = ordered_sid_rows(
    read_json(D17 / "rqkmeans.index.json")
)

constrained_rows = ordered_sid_rows(
    read_json(D18 / "constrained_index.json")
)

rqvae_final_rows = ordered_sid_rows(
    read_json(D20 / "rqvae_final.index.json")
)

faiss_codes = np.load(
    D17 / "rqkmeans_codes.npy"
)

constrained_codes = np.load(
    D18 / "constrained_codes.npy"
)

rqvae_raw_codes = np.load(
    D20 / "rqvae_raw_codes.npy"
)

rqvae_reassigned_codes = np.load(
    D20 / "rqvae_reassigned_codes.npy"
)

for codes in [
    faiss_codes,
    constrained_codes,
    rqvae_raw_codes,
    rqvae_reassigned_codes
]:
    validate_codes(codes)

baseline_m = collision_metrics(
    baseline_rows
)

faiss_raw_m = collision_metrics(
    faiss_codes
)

faiss_final_m = collision_metrics(
    faiss_rows
)

constrained_raw_m = collision_metrics(
    constrained_codes
)

constrained_final_m = collision_metrics(
    constrained_rows
)

rqvae_raw_m = collision_metrics(
    rqvae_raw_codes
)

rqvae_reassigned_m = collision_metrics(
    rqvae_reassigned_codes
)

rqvae_final_m = collision_metrics(
    rqvae_final_rows
)


# =====================================
# 5. 核对已有实验指标
# =====================================

assert baseline_m["unique_sid"] == 3670

assert np.isclose(
    faiss_raw_m["collision_rate"],
    old_summary.loc[
        "FAISS_RQ", "raw_collision_rate"
    ]
)

assert np.isclose(
    faiss_final_m["collision_rate"],
    old_summary.loc[
        "FAISS_RQ", "final_collision_rate"
    ]
)

assert np.isclose(
    constrained_raw_m["collision_rate"],
    old_summary.loc[
        "Constrained_RQ", "raw_collision_rate"
    ]
)

assert np.isclose(
    constrained_final_m["collision_rate"],
    old_summary.loc[
        "Constrained_RQ", "final_collision_rate"
    ]
)

for stage, metrics in [
    ("raw", rqvae_raw_m),
    ("reassigned", rqvae_reassigned_m),
    ("final", rqvae_final_m)
]:

    assert np.isclose(
        metrics["collision_rate"],
        rqvae_summary.loc[
            stage, "collision_rate"
        ]
    )

    assert metrics["unique_sid"] == (
        rqvae_summary.loc[
            stage, "unique_sid"
        ]
    )

assert np.array_equal(
    rqvae_raw_codes[:, :2],
    rqvae_reassigned_codes[:, :2]
)

assert constrained_final_m[
    "collision_rate"
] == 0

assert rqvae_final_m[
    "collision_rate"
] == 0

print("Independent collision checks: PASSED")


# =====================================
# 6. 生成四策略综合对照表
# =====================================

summary_rows = []

def build_row(
    method,
    train_items,
    raw,
    reassigned,
    final,
    final_rows,
    raw_mse,
    final_mse,
    valid_rate=np.nan
):

    lengths = np.array([
        len(row) for row in final_rows
    ])

    return {
        "method": method,
        "evaluation_items": N,
        "training_items": train_items,
        "coverage_rate": 1.0,
        "valid_sid_ratio": valid_rate,
        "unique_raw_sid":
            raw["unique_sid"]
            if raw else np.nan,
        "raw_collision_rate":
            raw["collision_rate"]
            if raw else np.nan,
        "raw_collision_groups":
            raw["collision_groups"]
            if raw else np.nan,
        "raw_duplicate_excess":
            raw["duplicate_excess"]
            if raw else np.nan,
        "raw_affected_items":
            raw["affected_items"]
            if raw else np.nan,
        "raw_affected_rate":
            raw["affected_rate"]
            if raw else np.nan,
        "raw_max_group_size":
            raw["max_group_size"]
            if raw else np.nan,
        "reassigned_collision_rate":
            reassigned["collision_rate"]
            if reassigned else np.nan,
        "unique_final_sid":
            final["unique_sid"],
        "final_collision_rate":
            final["collision_rate"],
        "final_collision_groups":
            final["collision_groups"],
        "final_affected_items":
            final["affected_items"],
        "mean_final_sid_length":
            float(lengths.mean()),
        "items_with_extra_tokens":
            int((lengths > 3).sum()),
        "raw_reconstruction_mse": raw_mse,
        "final_reconstruction_mse": final_mse
    }


summary_rows.append(
    build_row(
        "Prebuilt_SID",
        np.nan,
        None,
        None,
        baseline_m,
        baseline_rows,
        np.nan,
        np.nan
    )
)

for method, raw, final, rows in [
    (
        "FAISS_RQ",
        faiss_raw_m,
        faiss_final_m,
        faiss_rows
    ),
    (
        "Constrained_RQ",
        constrained_raw_m,
        constrained_final_m,
        constrained_rows
    )
]:

    mse = float(
        old_summary.loc[
            method, "reconstruction_mse"
        ]
    )

    summary_rows.append(
        build_row(
            method,
            N,
            raw,
            None,
            final,
            rows,
            mse,
            mse,
            float(old_summary.loc[
                method, "valid_sid_ratio"
            ])
        )
    )

summary_rows.append(
    build_row(
        "RQ_VAE",
        2048,
        rqvae_raw_m,
        rqvae_reassigned_m,
        rqvae_final_m,
        rqvae_final_rows,
        float(rqvae_summary.loc[
            "raw", "reconstruction_mse"
        ]),
        float(rqvae_summary.loc[
            "final", "reconstruction_mse"
        ]),
        float(rqvae_summary.loc[
            "final", "valid_rate"
        ])
    )
)

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "sid_strategy_comparison.csv",
    index=False
)

print("\n=== Four-strategy Comparison ===")

print(
    summary[[
        "method",
        "unique_raw_sid",
        "raw_collision_rate",
        "reassigned_collision_rate",
        "final_collision_rate",
        "mean_final_sid_length",
        "raw_reconstruction_mse"
    ]].to_string(index=False)
)


# =====================================
# 7. 统一各层码本指标
# =====================================

level_rows = []
frequency_rows = []


def analyze_levels(method, stage, codes):

    for i in range(3):

        freq = np.bincount(
            codes[:, i],
            minlength=K
        )

        used = int(
            np.count_nonzero(freq)
        )

        p = freq[freq > 0] / N

        level_rows.append({
            "method": method,
            "stage": stage,
            "level": i + 1,
            "capacity": K,
            "used_codes": used,
            "utilization": used / K,
            "min_frequency": int(freq.min()),
            "max_frequency": int(freq.max()),
            "mean_frequency": float(freq.mean()),
            "std_frequency": float(freq.std()),
            "cv": float(freq.std() / freq.mean()),
            "normalized_entropy": float(
                -(p * np.log(p)).sum()
                / np.log(K)
            )
        })

        for code, count in enumerate(freq):

            frequency_rows.append({
                "method": method,
                "stage": stage,
                "level": i + 1,
                "code_id": code,
                "frequency": int(count)
            })


# 预置SID只统计已观测编号

for i, prefix in enumerate(["a", "b", "c"]):

    counter = Counter()

    for row in baseline_rows:

        assert len(row) >= 3

        match = re.fullmatch(
            rf"<{prefix}_(\d+)>",
            row[i]
        )

        assert match is not None, row

        counter[int(match.group(1))] += 1

    freq = np.asarray(
        list(counter.values())
    )

    level_rows.append({
        "method": "Prebuilt_SID",
        "stage": "published",
        "level": i + 1,
        "capacity": np.nan,
        "used_codes": len(counter),
        "utilization": np.nan,
        "min_frequency": np.nan,
        "max_frequency": int(freq.max()),
        "mean_frequency": np.nan,
        "std_frequency": np.nan,
        "cv": np.nan,
        "normalized_entropy": np.nan
    })

    for code, count in sorted(
        counter.items()
    ):

        frequency_rows.append({
            "method": "Prebuilt_SID",
            "stage": "published",
            "level": i + 1,
            "code_id": code,
            "frequency": count
        })


analyze_levels(
    "FAISS_RQ", "raw", faiss_codes
)

analyze_levels(
    "Constrained_RQ",
    "raw",
    constrained_codes
)

analyze_levels(
    "RQ_VAE", "raw", rqvae_raw_codes
)

analyze_levels(
    "RQ_VAE",
    "reassigned",
    rqvae_reassigned_codes
)

levels = pd.DataFrame(level_rows)
frequencies = pd.DataFrame(frequency_rows)

levels.to_csv(
    OUT / "level_metrics_comparison.csv",
    index=False
)

frequencies.to_csv(
    OUT / "code_frequency_comparison.csv",
    index=False
)

# 核对DAY17-18已有的各层指标

old_levels = pd.read_csv(
    D1718 / "level_metrics_comparison.csv"
)

for _, row in old_levels.iterrows():

    current = levels[
        (levels["method"] == row["method"])
        & (levels["level"] == row["level"])
        & (levels["stage"] == "raw")
    ].iloc[0]

    assert np.isclose(
        current["cv"],
        row["cv_cluster_size"]
    )

    assert np.isclose(
        current["normalized_entropy"],
        row["normalized_entropy"]
    )

assert levels.loc[
    levels["method"] == "Prebuilt_SID",
    "used_codes"
].tolist() == [48, 256, 256]

print("Level metric verification: PASSED")


# =====================================
# 8. 重建误差及泛化指标
# =====================================

reconstruction = summary[[
    "method",
    "training_items",
    "evaluation_items",
    "raw_reconstruction_mse",
    "final_reconstruction_mse"
]].copy()

reconstruction.to_csv(
    OUT / "reconstruction_comparison.csv",
    index=False
)

subsets = pd.read_csv(
    D20 / "rqvae_subset_metrics.csv"
)

item_mse = pd.read_csv(
    D20 / "rqvae_item_mse.csv"
)

assert len(item_mse) == N

assert set(item_mse["item_id"]) == set(
    range(N)
)

train_ids = np.load(
    D19 / "train_item_ids.npy"
)

unseen_ids = np.load(
    D19 / "unseen_item_ids.npy"
)

assert len(train_ids) == 2048
assert len(unseen_ids) == 1638

assert np.intersect1d(
    train_ids, unseen_ids
).size == 0

assert np.array_equal(
    np.union1d(train_ids, unseen_ids),
    np.arange(N)
)

item_mse["seen_in_training"] = np.isin(
    item_mse["item_id"],
    train_ids
)

assert np.isfinite(
    item_mse[[
        "raw_mse",
        "reassigned_mse",
        "final_mse"
    ]].to_numpy()
).all()

for stage in ["raw", "reassigned"]:

    column = f"{stage}_mse"

    for subset, flag in [
        ("seen", True),
        ("unseen", False)
    ]:

        calculated = item_mse.loc[
            item_mse["seen_in_training"] == flag,
            column
        ].mean()

        saved = subsets.loc[
            (subsets["stage"] == stage)
            & (subsets["subset"] == subset),
            "reconstruction_mse"
        ].iloc[0]

        assert np.isclose(
            calculated, saved,
            atol=1e-7
        )

subsets.to_csv(
    OUT / "rqvae_generalization_metrics.csv",
    index=False
)

print("Reconstruction subset checks: PASSED")


# =====================================
# 9. Sinkhorn迭代记录
# =====================================

history = pd.read_csv(
    D20 / "rqvae_reassignment_history.csv"
)

assert history["round"].tolist() == list(
    range(21)
)

assert np.isclose(
    history.iloc[0]["collision_rate"],
    rqvae_raw_m["collision_rate"]
)

assert np.isclose(
    history.iloc[-1]["collision_rate"],
    rqvae_reassigned_m["collision_rate"]
)

history.to_csv(
    OUT / "sinkhorn_history.csv",
    index=False
)


# =====================================
# 10. 图1：四策略碰撞率比较
# =====================================

fig, ax = plt.subplots(figsize=(10, 5.8))

x = np.arange(len(METHODS))
width = 0.25

for j, (column, label) in enumerate([
    ("raw_collision_rate", "Raw"),
    ("reassigned_collision_rate", "Reassigned"),
    ("final_collision_rate", "Final / Published")
]):

    values = summary[column].to_numpy()

    for i, value in enumerate(values):

        if np.isfinite(value):

            pos = x[i] + (j - 1) * width

            ax.bar(
                pos,
                value,
                width=width * 0.9,
                color=f"C{j}",
                label=label if i == next(
                    k for k, v in enumerate(values)
                    if np.isfinite(v)
                ) else None
            )

            ax.text(
                pos,
                value + 0.004,
                f"{value:.2%}",
                ha="center",
                fontsize=8
            )

ax.set_xticks(x, LABELS)
ax.set_ylabel("Collision rate")

ax.yaxis.set_major_formatter(
    PercentFormatter(1.0)
)

ax.set_ylim(0, 0.26)
ax.set_title("SID Collision Rate Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig, "collision_comparison.png"
)


# =====================================
# 11. 图2：各层频率分布
# =====================================

for level in range(1, 4):

    fig, ax = plt.subplots(
        figsize=(10, 5.8)
    )

    for method, stage, label in [
        (
            "Prebuilt_SID",
            "published",
            "Prebuilt SID (observed)"
        ),
        (
            "FAISS_RQ",
            "raw",
            "FAISS RQ"
        ),
        (
            "Constrained_RQ",
            "raw",
            "Constrained RQ"
        ),
        (
            "RQ_VAE",
            "raw",
            "RQ-VAE"
        )
    ]:

        freq = frequencies.loc[
            (frequencies["method"] == method)
            & (frequencies["stage"] == stage)
            & (frequencies["level"] == level),
            "frequency"
        ].to_numpy()

        ranked = np.sort(freq)[::-1]

        ax.plot(
            np.arange(1, len(ranked) + 1),
            ranked,
            linewidth=1.5,
            label=label
        )

    ax.set_xlabel("Code frequency rank")
    ax.set_ylabel("Number of items")

    ax.set_title(
        f"Ranked Code Frequencies: Level {level}"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        f"code_frequency_level{level}.png"
    )


# =====================================
# 12. 图3：码本利用率及均衡性
# =====================================

raw_levels = levels[
    levels["stage"] == "raw"
]

for metric, ylabel, filename in [
    (
        "utilization",
        "Codebook utilization",
        "codebook_utilization.png"
    ),
    (
        "cv",
        "Coefficient of variation",
        "codebook_cv.png"
    ),
    (
        "normalized_entropy",
        "Normalized entropy",
        "codebook_entropy.png"
    )
]:

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    x = np.arange(3)
    width = 0.23

    for j, method in enumerate([
        "FAISS_RQ",
        "Constrained_RQ",
        "RQ_VAE"
    ]):

        values = raw_levels.loc[
            raw_levels["method"] == method,
            metric
        ].to_numpy()

        ax.bar(
            x + (j - 1) * width,
            values,
            width=width,
            label=method.replace("_", " ")
        )

    ax.set_xticks(
        x,
        ["Level 1", "Level 2", "Level 3"]
    )

    ax.set_ylabel(ylabel)
    ax.set_title(ylabel + " by Quantization Level")

    if metric == "utilization":

        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        ax.set_ylim(0, 1.1)

    if metric == "normalized_entropy":
        ax.set_ylim(0, 1.1)

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, filename)


# =====================================
# 13. 图4：重建MSE比较
# =====================================

fig, ax = plt.subplots(figsize=(9, 5.5))

mse_labels = [
    "FAISS RQ",
    "Constrained RQ",
    "RQ-VAE Raw",
    "RQ-VAE Reassigned"
]

mse_values = [
    old_summary.loc[
        "FAISS_RQ", "reconstruction_mse"
    ],
    old_summary.loc[
        "Constrained_RQ", "reconstruction_mse"
    ],
    rqvae_summary.loc[
        "raw", "reconstruction_mse"
    ],
    rqvae_summary.loc[
        "reassigned", "reconstruction_mse"
    ]
]

bars = ax.bar(
    mse_labels, mse_values
)

ax.bar_label(
    bars, fmt="%.4f", padding=3
)

ax.set_ylabel("MSE in original embedding space")
ax.set_title("Full-catalog Reconstruction Error")
ax.set_ylim(0, max(mse_values) * 1.2)
ax.tick_params(axis="x", rotation=10)
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig, "reconstruction_comparison.png"
)


# =====================================
# 14. 图5：已见与未见商品MSE
# =====================================

fig, ax = plt.subplots(figsize=(9, 5.5))

groups = [
    item_mse.loc[
        item_mse["seen_in_training"],
        "raw_mse"
    ],
    item_mse.loc[
        ~item_mse["seen_in_training"],
        "raw_mse"
    ],
    item_mse.loc[
        item_mse["seen_in_training"],
        "reassigned_mse"
    ],
    item_mse.loc[
        ~item_mse["seen_in_training"],
        "reassigned_mse"
    ]
]

ax.boxplot(
    groups,
    showmeans=True,
    showfliers=False
)

ax.set_xticks(
    [1, 2, 3, 4],
    [
        "Raw Seen",
        "Raw Unseen",
        "Reassigned Seen",
        "Reassigned Unseen"
    ]
)

ax.set_ylabel("Item-level reconstruction MSE")

ax.set_title(
    "RQ-VAE Reconstruction Generalization Gap"
)

ax.tick_params(axis="x", rotation=10)
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig, "rqvae_generalization.png"
)


# =====================================
# 15. 图6：Sinkhorn碰撞率变化
# =====================================

fig, ax = plt.subplots(figsize=(10, 5.8))

ax.plot(
    history["round"],
    history["collision_rate"],
    marker="o",
    markersize=4
)

ax.set_yscale("log")

ax.yaxis.set_major_formatter(
    PercentFormatter(1.0)
)

ax.set_xticks(
    range(0, 21, 2)
)

ax.set_xlabel("Reassignment round")
ax.set_ylabel("Collision rate (log scale)")

ax.set_title(
    "Collision Reduction during Sinkhorn Reassignment"
)

ax.grid(alpha=0.2)

save_figure(
    fig, "sinkhorn_history.png"
)


# =====================================
# 16. 图7：最终SID长度
# =====================================

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    LABELS,
    summary["mean_final_sid_length"]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=3
)

ax.set_ylabel("Mean SID length")
ax.set_title("Final / Published SID Length")
ax.set_ylim(
    0,
    summary["mean_final_sid_length"].max() * 1.15
)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig, "sid_length_comparison.png"
)


# =====================================
# 17. 保存综合实验发现
# =====================================

raw_mse = float(
    rqvae_summary.loc[
        "raw", "reconstruction_mse"
    ]
)

reassigned_mse = float(
    rqvae_summary.loc[
        "reassigned", "reconstruction_mse"
    ]
)

raw_seen_mse = float(
    subsets.loc[
        (subsets["stage"] == "raw")
        & (subsets["subset"] == "seen"),
        "reconstruction_mse"
    ].iloc[0]
)

raw_unseen_mse = float(
    subsets.loc[
        (subsets["stage"] == "raw")
        & (subsets["subset"] == "unseen"),
        "reconstruction_mse"
    ].iloc[0]
)

findings = {
    "evaluation_items": N,

    "sinkhorn_relative_collision_reduction":
        1 - (
            rqvae_reassigned_m["duplicate_excess"]
            / rqvae_raw_m["duplicate_excess"]
        ),

    "sinkhorn_relative_mse_increase":
        reassigned_mse / raw_mse - 1,

    "sinkhorn_best_observed_collision":
        float(history["collision_rate"].min()),

    "sinkhorn_final_collision":
        float(history.iloc[-1]["collision_rate"]),

    "raw_unseen_seen_mse_ratio":
        raw_unseen_mse / raw_seen_mse,

    "rqvae_suffix_items":
        int(sum(
            len(row) > 3
            for row in rqvae_final_rows
        )),

    "constrained_suffix_items":
        int(sum(
            len(row) > 3
            for row in constrained_rows
        )),

    "baseline_capacity_known": False,

    "baseline_raw_collision_known": False,

    "baseline_reconstruction_available": False,

    "strict_training_budget_control": False,

    "downstream_recommendation_evaluated": False,

    "validation_passed": True
}

with open(
    OUT / "stage3_key_findings.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        findings,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n=== Key Findings ===")

print(json.dumps(
    findings,
    indent=2,
    ensure_ascii=False
))

print("\nGenerated figures:")

for path in sorted(FIG.glob("*.png")):
    print(path.name)

print("\nDAY21 STRATEGY COMPARISON PASSED")