# Day 5｜RQ-VAE 张量形状记录

RQ-VAE 的输入是商品文本编码后得到的二维浮点数组，每行对应一件商品。目录 `data/Amazon/train` 下截图中显示的表格通常是推荐任务的交互数据。做本节实验时，优先在 `data/Amazon/index` 查找形如 `<类目>.emb-*.npy` 的商品向量文件。若只有 `*.item.json`，先用项目的 `rq/text2emb` 脚本把标题和描述编码为商品向量。

## 源码推导

下表沿用原笔记的示例配置 `B=32, D=2560, e_dim=32, L=3`。这些尺寸是推导示例，实际输入维度以 NumPy 文件的列数为准。

| 位置 | 张量及含义 | 通用形状 | 示例 |
|---|---|---|---|
| `RQVAE.forward()` 的入口 | 原始商品 Embedding `xs` | `[B, D]` | `[32, 2560]` |
| `self.encoder(xs)` | Encoder 输出 `z` | `[B, e_dim]` | `[32, 32]` |
| 每一级 `quantizer(residual, ...)` | 查表所得码本向量 `x_res` | `[B, e_dim]` | `[32, 32]` |
| `residual = residual - x_res` | 更新后的残差 | `[B, e_dim]` | `[32, 32]` |
| 每一级 `quantizer(residual, ...)` | 本级码本编号 `indices` | `[B]` | `[32]` |
| `x_q = x_q + x_res` | 所有级的码本向量之和 `x_q` | `[B, e_dim]` | `[32, 32]` |
| `torch.stack(all_indices, dim=-1)` | SID 编号矩阵，每行是一件商品 | `[B, L]` | `[32, 3]` |
| `self.decoder(x_q)` | 重建商品向量 `out` | `[B, D]` | `[32, 2560]` |

## 真实 Amazon Embedding 前向检查

在已安装项目依赖的 PowerShell 环境中运行。第一条搜索命令会列出候选文件。把第二条命令里的路径替换成你选择的类目的实际路径，例如 Industrial and Scientific 对应的文件。

```powershell
Set-Location 'D:\Projects\MiniOneRec'
Get-ChildItem .\data\Amazon -Recurse -File -Filter '*.npy' | Select-Object -ExpandProperty FullName
$env:RQVAE_EMB_PATH = '把这里替换为实际的商品 Embedding .npy 路径'

@'
import os
import numpy as np
import torch
from rq.models.rqvae import RQVAE

path = os.environ["RQVAE_EMB_PATH"]
data = np.load(path, mmap_mode="r", allow_pickle=False)
if data.ndim != 2 or min(data.shape) == 0 or data.dtype.kind != "f":
    raise ValueError(f"需要非空二维浮点商品向量，实际是 {data.shape}, {data.dtype}")

xs = torch.from_numpy(np.array(data[:32], dtype=np.float32, copy=True))
torch.manual_seed(0)
model = RQVAE(
    in_dim=xs.shape[1],
    num_emb_list=[8, 8, 8],
    e_dim=32,
    layers=[64],
    sk_epsilons=[0, 0, 0],
    kmeans_init=False,
).eval()

def trace_quantizer(stage):
    def hook(module, inputs, output):
        vec, _, idx = output
        print(f"第 {stage} 级：输入 {list(inputs[0].shape)}, "
              f"量化向量 {list(vec.shape)}, 索引 {list(idx.shape)}")
    return hook

hooks = [
    layer.register_forward_hook(trace_quantizer(stage))
    for stage, layer in enumerate(model.rq.vq_layers, start=1)
]
hooks.append(model.encoder.register_forward_hook(
    lambda module, inputs, output: print("Encoder 输出", list(output.shape))
))
hooks.append(model.decoder.register_forward_pre_hook(
    lambda module, inputs: print("Decoder 输入 x_q", list(inputs[0].shape))
))

print("商品向量文件", path)
print("原始批次 xs", list(xs.shape))
with torch.no_grad():
    out, rq_loss, indices = model(xs, use_sk=False)
    for hook in hooks:
        hook.remove()
    sid = model.get_indices(xs, use_sk=False)

print("SID 矩阵", list(indices.shape))
print("Decoder 输出 out", list(out.shape))
print("两条路径编号一致", torch.equal(indices, sid))
'@ | python -
```

这段实验用真实商品向量和随机初始化的码本验证张量流转，无需完整训练。实验中的码本规模和隐藏层大小都属于演示配置。检查正式模型的形状时，可另用项目配置和训练好的 checkpoint。

## 实测结果

在 Windows 的 `rechub` Conda 环境中运行 `python check_rqvae_shapes.py`。输入文件为 `data/Amazon/index/Industrial_and_Scientific.emb-qwen-td.npy`，包含 3,686 件商品，每件 2,560 维。原文件为 `float16`，本次取前 32 件商品并转换为 `torch.float32` 做前向计算。模型使用随机初始化的参数进行检查。

| 检查项 | 实际输出 |
|---|---|
| 完整 Embedding 数据 | `[3686, 2560]` |
| 本批输入 | `[32, 2560]` |
| Encoder 输出 | `[32, 32]` |
| 第 1 级输入、量化向量、索引 | `[32, 32]`、`[32, 32]`、`[32]` |
| 第 2 级输入、量化向量、索引 | `[32, 32]`、`[32, 32]`、`[32]` |
| 第 3 级输入、量化向量、索引 | `[32, 32]`、`[32, 32]`、`[32]` |
| Decoder 输入（累计量化向量） | `[32, 32]` |
| Decoder 重建输出 | `[32, 2560]` |
| 量化损失 `rq_loss` | `3.520449`（标量） |
| SID 矩阵 | `[32, 3]` |
| 前 3 条示例 SID | `[[6, 2, 3], [1, 4, 7], [1, 2, 3]]` |
| `forward()` 与 `get_indices()` 的编号一致 | `True` |

**检查通过。** 真实数据上的张量形状与源码推导一致。示例 SID 和量化损失来自随机初始化的模型，用于验证前向流程。
