import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# =====================================
# 1. 路径与实验配置
# =====================================

ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = (
    ROOT / "study_outputs" / "day19"
    / "training_logs"
)

OUT = ROOT / "study_outputs" / "day21"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_ITEMS = 2048
BATCHES_PER_EPOCH = 4

EXPERIMENTS = {
    "Pilot": {
        "file": "rqvae_train.log",
        "epochs": 5,
        "eval_step": 1
    },
    "Exp_A": {
        "file": "rqvae_exp_a.log",
        "epochs": 100,
        "eval_step": 5
    },
    "Exp_A2": {
        "file": "rqvae_exp_a2.log",
        "epochs": 1000,
        "eval_step": 20
    }
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300
})


# =====================================
# 2. 日志匹配规则
# =====================================

NUMBER = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

TRAIN_PATTERN = re.compile(
    rf"epoch\s+(\d+)\s+training\s*"
    rf"\[\s*time:\s*({NUMBER})s,\s*"
    rf"train loss:\s*({NUMBER}),\s*"
    rf"reconstruction loss:\s*({NUMBER})"
)

EVAL_PATTERN = re.compile(
    rf"epoch\s+(\d+)\s+evaluating\s*"
    rf"\[\s*time:\s*({NUMBER})s,\s*"
    rf"collision_rate:\s*({NUMBER})"
)

BEST_LOSS_PATTERN = re.compile(
    rf"Best Loss\s+({NUMBER})"
)

BEST_COLLISION_PATTERN = re.compile(
    rf"Best Collision Rate\s+({NUMBER})"
)


# =====================================
# 3. 提取单次实验日志
# =====================================

def parse_log(name, config):

    path = LOG_DIR / config["file"]

    assert path.is_file(), path

    text = path.read_text(
        encoding="utf-8",
        errors="replace"
    )
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    train_records = []

    for match in TRAIN_PATTERN.finditer(text):

        epoch, elapsed, loss, recon = (
            match.groups()
        )

        epoch = int(epoch) + 1
        loss = float(loss)
        recon = float(recon)

        train_records.append({
            "experiment": name,
            "epoch": epoch,
            "optimizer_steps":
                epoch * BATCHES_PER_EPOCH,
            "train_seconds": float(elapsed),
            "epoch_total_loss": loss,
            "epoch_reconstruction_loss": recon,
            "mean_total_loss":
                loss / BATCHES_PER_EPOCH,
            "mean_reconstruction_loss":
                recon / BATCHES_PER_EPOCH,
            "mean_quantization_loss":
                (loss - recon)
                / BATCHES_PER_EPOCH
        })

    eval_records = []

    for match in EVAL_PATTERN.finditer(text):

        epoch, elapsed, collision = (
            match.groups()
        )

        epoch = int(epoch) + 1

        collision = float(collision)

        duplicate_excess = round(
            collision * N_ITEMS
        )

        exact_collision = (
            duplicate_excess / N_ITEMS
        )

        assert abs(
            exact_collision - collision
        ) <= 0.00000051

        eval_records.append({
            "experiment": name,
            "epoch": epoch,
            "evaluation_seconds": float(elapsed),
            "collision_rate": exact_collision,
            "duplicate_excess": duplicate_excess,
            "unique_sid":
                N_ITEMS - duplicate_excess
        })

    train = pd.DataFrame(train_records)
    evaluation = pd.DataFrame(eval_records)

    # ---- 验证日志完整性 ----

    assert len(train) == config["epochs"], (
        name, "training records", len(train)
    )

    assert len(evaluation) == (
        config["epochs"] // config["eval_step"]
    ), (name, "evaluation records")

    assert not train["epoch"].duplicated().any()
    assert not evaluation["epoch"].duplicated().any()

    assert train["epoch"].tolist() == list(
        range(1, config["epochs"] + 1)
    )

    assert evaluation["epoch"].tolist() == list(
        range(
            config["eval_step"],
            config["epochs"] + 1,
            config["eval_step"]
        )
    )

    assert np.isfinite(
        train.select_dtypes(include="number")
    ).all().all()

    # ---- 核对作者打印的最佳结果 ----

    best_loss = float(
        BEST_LOSS_PATTERN.findall(text)[-1]
    )

    best_collision = float(
        BEST_COLLISION_PATTERN.findall(text)[-1]
    )

    best_row = evaluation.loc[
        evaluation["collision_rate"].idxmin()
    ]

    assert np.isclose(
        best_collision,
        best_row["collision_rate"],
        atol=1e-10,
        rtol=0
    )

    # 作者best loss按评价轮次更新
    evaluated_train = train[
        train["epoch"].isin(evaluation["epoch"])
    ]

    assert np.isclose(
        best_loss,
        evaluated_train["epoch_total_loss"].min(),
        atol=0.000051,
        rtol=0
    )

    summary = {
        "experiment": name,
        "training_items": N_ITEMS,
        "epochs": config["epochs"],
        "optimizer_steps":
            config["epochs"] * BATCHES_PER_EPOCH,
        "evaluation_interval":
            config["eval_step"],
        "evaluation_records": len(evaluation),
        "best_epoch_total_loss": best_loss,
        "best_collision_rate": best_collision,
        "best_collision_epoch":
            int(best_row["epoch"]),
        "best_unique_sid":
            int(best_row["unique_sid"]),
        "final_collision_rate":
            float(evaluation.iloc[-1]["collision_rate"]),
        "final_mean_reconstruction_loss":
            float(train.iloc[-1]["mean_reconstruction_loss"]),
        "log_validation_passed": True
    }

    merged = train.merge(
        evaluation,
        on=["experiment", "epoch"],
        how="left",
        validate="one_to_one"
    )

    print(
        f"{name}: "
        f"{len(train)} training records, "
        f"{len(evaluation)} evaluations"
    )

    print(
        f"Best collision: "
        f"{best_collision:.6%}, "
        f"epoch={summary['best_collision_epoch']}"
    )

    return merged, evaluation, summary


# =====================================
# 4. 汇总三次实验
# =====================================

all_training = []
all_evaluation = []
all_summary = []

for name, config in EXPERIMENTS.items():

    training, evaluation, summary = (
        parse_log(name, config)
    )

    all_training.append(training)
    all_evaluation.append(evaluation)
    all_summary.append(summary)

training_df = pd.concat(
    all_training,
    ignore_index=True
)

evaluation_df = pd.concat(
    all_evaluation,
    ignore_index=True
)

summary_df = pd.DataFrame(all_summary)

training_df.to_csv(
    OUT / "rqvae_training_metrics.csv",
    index=False
)

evaluation_df.to_csv(
    OUT / "rqvae_collision_history.csv",
    index=False
)

summary_df.to_csv(
    OUT / "rqvae_training_summary.csv",
    index=False
)

assert len(training_df) == 1105
assert len(evaluation_df) == 75

print("\n=== Training Summary ===")

print(
    summary_df[[
        "experiment",
        "epochs",
        "best_collision_rate",
        "best_collision_epoch",
        "best_unique_sid"
    ]].to_string(index=False)
)


# =====================================
# 5. 图1：完整训练损失
# =====================================

a2 = training_df[
    training_df["experiment"] == "Exp_A2"
]

fig, ax = plt.subplots(figsize=(10, 5.8))

ax.plot(
    a2["epoch"],
    a2["mean_total_loss"],
    label="Total loss",
    linewidth=1.2
)

ax.plot(
    a2["epoch"],
    a2["mean_reconstruction_loss"],
    label="Reconstruction loss",
    linewidth=1.2
)

ax.plot(
    a2["epoch"],
    a2["mean_quantization_loss"],
    label="Quantization loss",
    linewidth=1.2
)

ax.set_yscale("symlog", linthresh=0.01)

ax.set_xlabel("Epoch")
ax.set_ylabel("Mean batch loss (symlog scale)")
ax.set_title("RQ-VAE Training Loss over 1000 Epochs")

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "rqvae_training_loss.png",
    bbox_inches="tight"
)

plt.close(fig)


# =====================================
# 6. 图2：三次实验碰撞率收敛
# =====================================

fig, ax = plt.subplots(figsize=(10, 5.8))

for name in EXPERIMENTS:

    part = evaluation_df[
        evaluation_df["experiment"] == name
    ]

    ax.plot(
        part["epoch"],
        part["collision_rate"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label=name
    )

ax.set_xscale("log")

ax.set_xlabel("Epoch (log scale)")
ax.set_ylabel("Collision rate")

ax.yaxis.set_major_formatter(
    PercentFormatter(1.0)
)

ax.set_ylim(0, 1.05)

ax.set_title(
    "RQ-VAE Collision Rate across Training Budgets"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "rqvae_collision_convergence.png",
    bbox_inches="tight"
)

plt.close(fig)


# =====================================
# 7. 图3：1000轮编码恢复过程
# =====================================

a2_eval = evaluation_df[
    evaluation_df["experiment"] == "Exp_A2"
]

best = a2_eval.loc[
    a2_eval["collision_rate"].idxmin()
]

fig, ax = plt.subplots(figsize=(10, 5.8))

ax.plot(
    a2_eval["epoch"],
    a2_eval["unique_sid"],
    marker="o",
    markersize=3,
    linewidth=1.8,
    label="Unique SID"
)

ax.axhline(
    N_ITEMS,
    linestyle="--",
    alpha=0.7,
    label="Theoretical maximum"
)

ax.scatter(
    best["epoch"],
    best["unique_sid"],
    s=65,
    zorder=5
)

ax.annotate(
    f"Best: {int(best['unique_sid'])} SIDs\n"
    f"Epoch {int(best['epoch'])}",
    xy=(best["epoch"], best["unique_sid"]),
    xytext=(690, 1450),
    arrowprops={"arrowstyle": "->"}
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Number of unique SIDs")

ax.set_ylim(0, 2200)

ax.set_title(
    "Recovery of SID Diversity during RQ-VAE Training"
)

ax.grid(alpha=0.2)
ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    FIG / "rqvae_sid_diversity_recovery.png",
    bbox_inches="tight"
)

plt.close(fig)


# =====================================
# 8. 保存分析配置
# =====================================

config = {
    "training_items": N_ITEMS,
    "batches_per_epoch": BATCHES_PER_EPOCH,
    "experiments": EXPERIMENTS,
    "training_records": len(training_df),
    "evaluation_records": len(evaluation_df),
    "missing_evaluations_preserved": True,
    "collision_rates_recovered_from_item_counts": True,
    "validation_passed": True
}

with open(
    OUT / "rqvae_training_analysis_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(config, f, indent=2)

print("\nGenerated figures:")

for path in sorted(FIG.glob("rqvae_*.png")):
    print(path.name)

print("\nDAY21 TRAINING ANALYSIS PASSED")