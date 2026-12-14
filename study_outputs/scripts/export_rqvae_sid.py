import sys
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/MiniOneRec")
sys.path.insert(0, str(ROOT / "rq"))

from models.rqvae import RQVAE


# =====================================
# 1. 实验配置
# =====================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--embedding",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    parser.add_argument(
        "--device",
        default="cuda:0"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--max-rounds",
        type=int,
        default=20
    )

    return parser.parse_args()


def file_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def model_hash(model):
    h = hashlib.sha256()

    for name, tensor in sorted(
        model.state_dict().items()
    ):
        h.update(name.encode("utf-8"))

        h.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    return h.hexdigest()


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            obj, f,
            indent=2,
            ensure_ascii=False
        )


# =====================================
# 2. 恢复RQ-VAE模型
# =====================================

def load_model(path, in_dim, device):

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    args = ckpt["args"]

    model = RQVAE(
        in_dim=in_dim,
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

    for name, tensor in model.state_dict().items():
        assert torch.isfinite(tensor).all(), name

    metadata = {
        "epoch": int(ckpt["epoch"]),
        "training_config": vars(args),
        "best_collision_rate":
            float(ckpt["best_collision_rate"])
    }

    return model, metadata


# =====================================
# 3. 全量最近邻编码
# =====================================

@torch.no_grad()
def encode_all_items(
    model, x, device, batch_size
):

    results = []

    for start in range(
        0, len(x), batch_size
    ):

        batch = torch.from_numpy(
            x[start:start + batch_size]
        ).to(device)

        codes = model.get_indices(
            batch,
            use_sk=False
        )

        results.append(
            codes.cpu().numpy()
        )

    codes = np.concatenate(
        results, axis=0
    ).astype(np.int64)

    return codes


def validate_codes(codes, n):

    assert codes.shape == (n, 3)
    assert np.issubdtype(
        codes.dtype, np.integer
    )

    assert codes.min() >= 0
    assert codes.max() < 256


# =====================================
# 4. SID质量分析
# =====================================

def collision_metrics(codes):

    keys = [
        tuple(row)
        for row in codes
    ]

    counts = Counter(keys)

    n = len(keys)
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


def get_collision_groups(codes):

    groups = defaultdict(list)

    for item_id, row in enumerate(codes):
        groups[tuple(row)].append(item_id)

    return [
        ids for ids in groups.values()
        if len(ids) > 1
    ]


def level_statistics(codes, stage):

    metrics = []
    frequency = []

    for level in range(3):

        freq = np.bincount(
            codes[:, level],
            minlength=256
        )

        used = int(
            np.count_nonzero(freq)
        )

        p = freq[freq > 0] / len(codes)

        metrics.append({
            "stage": stage,
            "level": level + 1,
            "capacity": 256,
            "used_codes": used,
            "utilization": used / 256,
            "min_frequency": int(freq.min()),
            "max_frequency": int(freq.max()),
            "mean_frequency": float(freq.mean()),
            "std_frequency": float(freq.std()),
            "cv": float(freq.std() / freq.mean()),
            "normalized_entropy": float(
                -(p * np.log(p)).sum()
                / np.log(256)
            )
        })

        for code_id, count in enumerate(freq):

            frequency.append({
                "stage": stage,
                "level": level + 1,
                "code_id": code_id,
                "frequency": int(count)
            })

    return metrics, frequency


# =====================================
# 5. Sinkhorn重分配
# =====================================

@torch.no_grad()
def reassign_collisions(
    model,
    x,
    raw_codes,
    device,
    max_rounds
):

    codes = raw_codes.copy()

    history = []

    initial = collision_metrics(codes)
    initial["round"] = 0
    initial["changed_items"] = 0

    history.append(initial)

    # 与作者generate_indices.py一致：
    # 前两层关闭Sinkhorn
    for vq in model.rq.vq_layers[:-1]:
        vq.sk_epsilon = 0.0

    # 最后一层启用Sinkhorn
    model.rq.vq_layers[-1].sk_epsilon = 0.003

    # 检查最后一层重新分配时的
    # 距离矩阵是否产生非有限值
    for round_id in range(
        1, max_rounds + 1
    ):

        groups = get_collision_groups(codes)

        if not groups:
            break

        previous = codes.copy()

        for group in groups:

            group_ids = np.asarray(
                group,
                dtype=np.int64
            )

            batch = torch.from_numpy(
                x[group_ids]
            ).to(device)

            assert torch.isfinite(batch).all()

            new_codes = model.get_indices(
                batch,
                use_sk=True
            ).cpu().numpy()

            validate_codes(
                new_codes,
                len(group_ids)
            )

            # 理论上前两层应保持不变
            assert np.array_equal(
                new_codes[:, :2],
                raw_codes[group_ids, :2]
            ), "Unexpected prefix change"

            codes[group_ids] = new_codes

        changed = int(
            np.any(
                previous != codes,
                axis=1
            ).sum()
        )

        result = collision_metrics(codes)
        result["round"] = round_id
        result["changed_items"] = changed

        history.append(result)

        print(
            f"Round {round_id:02d}: "
            f"collision={result['collision_rate']:.6%}, "
            f"unique={result['unique_sid']}, "
            f"changed={changed}"
        )

    return codes, history


# =====================================
# 6. SID Token转换与后缀去重
# =====================================

def tokens_from_codes(row):

    return [
        f"<a_{int(row[0])}>",
        f"<b_{int(row[1])}>",
        f"<c_{int(row[2])}>"
    ]


def codes_to_json(codes):

    return {
        str(item_id): tokens_from_codes(row)
        for item_id, row in enumerate(codes)
    }


def deduplicate_sid(codes):

    counts = Counter(
        map(tuple, codes)
    )

    rank = Counter()

    result = {}

    for item_id, row in enumerate(codes):

        key = tuple(row)
        sid = tokens_from_codes(row)

        if counts[key] > 1:

            rank[key] += 1

            sid.append(
                f"<d_{rank[key]}>"
            )

        result[str(item_id)] = sid

    return result


# =====================================
# 7. 根据整数编码计算重建误差
# =====================================

@torch.no_grad()
def reconstruction_mse(
    model,
    x,
    codes,
    device,
    batch_size
):

    codebooks = model.rq.get_codebook()

    results = []

    for start in range(
        0, len(x), batch_size
    ):

        batch = torch.from_numpy(
            x[start:start + batch_size]
        ).to(device)

        c = torch.as_tensor(
            codes[start:start + batch_size],
            dtype=torch.long,
            device=device
        )

        z_q = (
            codebooks[0, c[:, 0]]
            + codebooks[1, c[:, 1]]
            + codebooks[2, c[:, 2]]
        )

        reconstructed = model.decoder(z_q)

        assert torch.isfinite(
            reconstructed
        ).all()

        mse = (
            (reconstructed - batch) ** 2
        ).mean(dim=1)

        results.append(
            mse.cpu().numpy()
        )

    return np.concatenate(results)


# =====================================
# 8. 已见与未见商品分组评价
# =====================================

def evaluate_subsets(
    codes,
    item_mse,
    train_ids,
    unseen_ids,
    stage
):

    results = []

    global_counts = Counter(
        map(tuple, codes)
    )

    groups = {
        "all": np.arange(len(codes)),
        "seen": train_ids,
        "unseen": unseen_ids
    }

    for name, ids in groups.items():

        subset_codes = codes[ids]

        result = collision_metrics(
            subset_codes
        )

        global_affected = sum(
            global_counts[tuple(row)] > 1
            for row in subset_codes
        )

        result.update({
            "stage": stage,
            "subset": name,
            "reconstruction_mse":
                float(item_mse[ids].mean()),
            "global_affected_rate":
                global_affected / len(ids)
        })

        results.append(result)

    return results


# =====================================
# 9. 最终SID对齐验证
# =====================================

def validate_final_sid(
    sid_map, codes
):

    expected_ids = {
        str(i)
        for i in range(len(codes))
    }

    assert set(sid_map) == expected_ids

    all_sid = [
        tuple(v)
        for v in sid_map.values()
    ]

    assert len(set(all_sid)) == len(codes)

    counts = Counter(map(tuple, codes))
    rank = Counter()

    for i, row in enumerate(codes):

        expected = tokens_from_codes(row)

        key = tuple(row)

        if counts[key] > 1:
            rank[key] += 1
            expected.append(
                f"<d_{rank[key]}>"
            )

        assert sid_map[str(i)] == expected


# =====================================
# 10. 主程序
# =====================================

def main():

    args = parse_args()

    out = Path(args.output_dir)
    out.mkdir(
        parents=True,
        exist_ok=True
    )

    source = Path(args.embedding)
    ckpt_path = Path(args.checkpoint)

    device = torch.device(args.device)

    source_hash = file_hash(source)

    assert source_hash == (
        "91a1c875e4b009f3a07b5febf00c2ef62"
        "a3813a55cfe873b825e18e32df1dd0b"
    )

    x = np.load(source).astype(np.float32)

    assert x.shape == (3686, 2560)
    assert np.isfinite(x).all()

    train_ids = np.load(
        "/workspace/data/day19/train_item_ids.npy"
    )

    unseen_ids = np.load(
        "/workspace/data/day19/unseen_item_ids.npy"
    )

    assert len(train_ids) == 2048
    assert len(unseen_ids) == 1638

    assert np.intersect1d(
        train_ids, unseen_ids
    ).size == 0

    assert np.array_equal(
        np.union1d(train_ids, unseen_ids),
        np.arange(len(x))
    )

    print("=" * 60)
    print("DAY20 Full Catalog SID Export")
    print("=" * 60)

    model, metadata = load_model(
        ckpt_path,
        x.shape[1],
        device
    )

    assert metadata["epoch"] == 939

    hash_before = model_hash(model)

    print("Checkpoint loaded: PASSED")
    print("Catalog shape:", x.shape)
    print("Checkpoint epoch:", metadata["epoch"])

    # ---- Raw ----

    print("\n=== RAW ENCODING ===")

    raw_codes = encode_all_items(
        model,
        x,
        device,
        args.batch_size
    )

    validate_codes(raw_codes, len(x))

    raw_metrics = collision_metrics(
        raw_codes
    )

    print(raw_metrics)

    # 训练子集碰撞率参考核验
    seen_raw = collision_metrics(
        raw_codes[train_ids]
    )

    print(
        "Seen-item collision:",
        seen_raw["collision_rate"]
    )

    print(
        "DAY19 reference collision:",
        metadata["best_collision_rate"]
    )

    np.save(
        out / "rqvae_raw_codes.npy",
        raw_codes
    )

    save_json(
        codes_to_json(raw_codes),
        out / "rqvae_raw.index.json"
    )

    # ---- Reassigned ----

    print("\n=== SINKHORN REASSIGNMENT ===")

    reassigned_codes, history = (
        reassign_collisions(
            model,
            x,
            raw_codes,
            device,
            args.max_rounds
        )
    )

    validate_codes(
        reassigned_codes,
        len(x)
    )

    reassigned_metrics = collision_metrics(
        reassigned_codes
    )

    np.save(
        out / "rqvae_reassigned_codes.npy",
        reassigned_codes
    )

    save_json(
        codes_to_json(reassigned_codes),
        out / "rqvae_reassigned.index.json"
    )

    pd.DataFrame(history).to_csv(
        out / "rqvae_reassignment_history.csv",
        index=False
    )

    # ---- Final ----

    print("\n=== FINAL DEDUPLICATION ===")

    final_sid = deduplicate_sid(
        reassigned_codes
    )

    validate_final_sid(
        final_sid,
        reassigned_codes
    )

    save_json(
        final_sid,
        out / "rqvae_final.index.json"
    )

    final_loaded = json.loads(
        (out / "rqvae_final.index.json")
        .read_text(encoding="utf-8")
    )

    validate_final_sid(
        final_loaded,
        reassigned_codes
    )

    final_metrics = collision_metrics(
        list(final_sid.values())
    )

    final_lengths = np.array([
        len(final_sid[str(i)])
        for i in range(len(x))
    ])

    assert final_metrics["collision_rate"] == 0

    print("Final uniqueness: PASSED")
    print("Mean SID length:", final_lengths.mean())

    # ---- Reconstruction ----

    print("\n=== RECONSTRUCTION ===")

    raw_mse = reconstruction_mse(
        model,
        x,
        raw_codes,
        device,
        args.batch_size
    )

    reassigned_mse = reconstruction_mse(
        model,
        x,
        reassigned_codes,
        device,
        args.batch_size
    )

    assert np.isfinite(raw_mse).all()
    assert np.isfinite(reassigned_mse).all()

    print("Raw MSE:", raw_mse.mean())
    print("Reassigned MSE:", reassigned_mse.mean())

    # ---- Overall metrics ----

    raw_metrics.update({
        "stage": "raw",
        "coverage_rate": 1.0,
        "valid_rate": 1.0,
        "mean_sid_length": 3.0,
        "reconstruction_mse":
            float(raw_mse.mean())
    })

    reassigned_metrics.update({
        "stage": "reassigned",
        "coverage_rate": 1.0,
        "valid_rate": 1.0,
        "mean_sid_length": 3.0,
        "reconstruction_mse":
            float(reassigned_mse.mean())
    })

    final_metrics.update({
        "stage": "final",
        "coverage_rate": 1.0,
        "valid_rate": 1.0,
        "mean_sid_length":
            float(final_lengths.mean()),
        "reconstruction_mse":
            float(reassigned_mse.mean())
    })

    pd.DataFrame([
        raw_metrics,
        reassigned_metrics,
        final_metrics
    ]).to_csv(
        out / "rqvae_sid_metrics.csv",
        index=False
    )

    # ---- Level metrics ----

    all_level = []
    all_freq = []

    for stage, codes in [
        ("raw", raw_codes),
        ("reassigned", reassigned_codes)
    ]:

        level, freq = level_statistics(
            codes, stage
        )

        all_level.extend(level)
        all_freq.extend(freq)

    pd.DataFrame(all_level).to_csv(
        out / "rqvae_level_metrics.csv",
        index=False
    )

    pd.DataFrame(all_freq).to_csv(
        out / "rqvae_code_frequency.csv",
        index=False
    )

    # ---- Seen and unseen items ----

    subset_results = []

    subset_results.extend(
        evaluate_subsets(
            raw_codes,
            raw_mse,
            train_ids,
            unseen_ids,
            "raw"
        )
    )

    subset_results.extend(
        evaluate_subsets(
            reassigned_codes,
            reassigned_mse,
            train_ids,
            unseen_ids,
            "reassigned"
        )
    )

    pd.DataFrame(subset_results).to_csv(
        out / "rqvae_subset_metrics.csv",
        index=False
    )

    pd.DataFrame({
        "item_id": np.arange(len(x)),
        "seen_in_training": np.isin(
            np.arange(len(x)),
            train_ids
        ),
        "raw_mse": raw_mse,
        "reassigned_mse": reassigned_mse,
        "final_mse": reassigned_mse,
        "final_sid_length": final_lengths
    }).to_csv(
        out / "rqvae_item_mse.csv",
        index=False
    )

    np.save(
        out / "rqvae_codebooks.npy",
        model.rq.get_codebook()
        .detach().cpu().numpy()
    )

    # ---- Final validation ----

    hash_after = model_hash(model)

    assert hash_before == hash_after

    assert file_hash(source) == source_hash

    print("\nModel weight protection: PASSED")
    print("Original data protection: PASSED")
    print("Item alignment: PASSED")

    config = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256":
            file_hash(ckpt_path),
        "embedding_sha256": source_hash,
        "model_metadata": metadata,
        "total_items": len(x),
        "seen_items": len(train_ids),
        "unseen_items": len(unseen_ids),
        "batch_size": args.batch_size,
        "device": str(device),
        "sinkhorn_epsilon": 0.003,
        "sinkhorn_iterations": 50,
        "max_rounds": args.max_rounds,
        "actual_rounds": len(history) - 1,
        "model_hash_before": hash_before,
        "model_hash_after": hash_after,
        "suffix_deduplication": True,
        "validation_passed": True
    }

    save_json(
        config,
        out / "rqvae_export_config.json"
    )

    print("\n=== FINAL COMPARISON ===")

    print(
        pd.DataFrame([
            raw_metrics,
            reassigned_metrics,
            final_metrics
        ])[[
            "stage",
            "unique_sid",
            "collision_rate",
            "mean_sid_length",
            "reconstruction_mse"
        ]].to_string(index=False)
    )

    print("\nDAY20 SID EXPORT PASSED")
    print("Results saved to:", out)


if __name__ == "__main__":
    main()