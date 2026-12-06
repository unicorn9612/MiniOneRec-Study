"""Use a small batch of real Amazon item embeddings to inspect MiniOneRec."""

import sys
from pathlib import Path

import numpy as np
import torch


# To inspect the other category, change this to "Office_Products".
DATASET = "Industrial_and_Scientific"
BATCH_SIZE = 32
CODE_DIM = 32
CODEBOOK_SIZES = [8, 8, 8]


def find_project_root():
    """Locate MiniOneRec from the script's location, regardless of the terminal cwd."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "rq" / "models" / "rqvae.py").is_file():
            return parent
    raise SystemExit("请把本脚本放在 MiniOneRec 项目内，例如 study_outputs\\scripts。")


def main():
    root = find_project_root()
    sys.path.insert(0, str(root))
    from rq.models.rqvae import RQVAE

    embedding_path = root / "data" / "Amazon" / "index" / f"{DATASET}.emb-qwen-td.npy"
    if not embedding_path.is_file():
        raise SystemExit(f"找不到商品向量文件：{embedding_path}")

    # Read just the requested rows and match the model's float32 dtype.
    embeddings = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
    if embeddings.ndim != 2 or not all(embeddings.shape) or embeddings.dtype.kind != "f":
        raise SystemExit(f"需要非空的二维浮点数组，实际为 {embeddings.shape}, {embeddings.dtype}。")
    xs = torch.from_numpy(np.array(embeddings[:BATCH_SIZE], dtype=np.float32, copy=True))
    batch_size, input_dim = xs.shape

    torch.manual_seed(0)
    model = RQVAE(
        in_dim=input_dim,
        num_emb_list=CODEBOOK_SIZES,
        e_dim=CODE_DIM,
        layers=[64],
        sk_epsilons=[0.0] * len(CODEBOOK_SIZES),
        kmeans_init=False,
    ).eval()

    def inspect_stage(stage):
        def report(module, inputs, outputs):
            quantized, _, indices = outputs
            print(f"第 {stage} 级 | 输入 {list(inputs[0].shape)} "
                  f"| 量化向量 {list(quantized.shape)} | 索引 {list(indices.shape)}")
        return report

    hooks = [model.encoder.register_forward_hook(
        lambda module, inputs, output: print("Encoder 输出:", list(output.shape))
    )]
    for stage, layer in enumerate(model.rq.vq_layers, start=1):
        hooks.append(layer.register_forward_hook(inspect_stage(stage)))
    hooks.append(model.decoder.register_forward_pre_hook(
        lambda module, inputs: print("Decoder 输入（累计量化向量）:", list(inputs[0].shape))
    ))

    print("使用真实商品向量和随机初始化模型做前向检查。")
    print("数据文件:", embedding_path)
    print("完整数据形状:", list(embeddings.shape), "| 存储类型:", embeddings.dtype)
    print("本批输入:", list(xs.shape), "| 计算类型:", xs.dtype)

    with torch.no_grad():
        try:
            out, rq_loss, indices = model(xs, use_sk=False)
        finally:
            for hook in hooks:
                hook.remove()
        exported_indices = model.get_indices(xs, use_sk=False)

    print("Decoder 重建输出:", list(out.shape))
    print("量化损失:", f"{rq_loss.item():.6f}", "（标量）")
    print("SID 矩阵:", list(indices.shape))
    print("前 3 条示例 SID:", indices[:3].tolist())
    matches = torch.equal(indices, exported_indices)
    print("与 get_indices() 的编号一致:", matches)
    if out.shape != xs.shape or indices.shape != (batch_size, len(CODEBOOK_SIZES)) or not matches:
        raise SystemExit("形状或 SID 一致性检查未通过。")
    print("检查通过。")


if __name__ == "__main__":
    main()
