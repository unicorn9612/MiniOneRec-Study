# Amazon 商品 Embedding 审计

本地文件为 `data/Amazon/index/Industrial_and_Scientific.emb-qwen-td.npy`。向量来自商品文本，项目的文本编码流程将标题与描述交给预训练文本模型，并以注意力掩码排除 padding 位置后执行平均池化。池化消去的是文本序列长度维，商品向量仍保留模型的隐藏维度。

| 项目 | 已记录的本地实测 |
|---|---:|
| 数组形状 | `[3686, 2560]` |
| 存储类型 | `float16` |
| NaN 数 | 0 |
| Inf 数 | 0 |
| 全零向量数 | 0 |

原审计终端还输出了 L2 范数，均值 92.1875，最小 75.9375，最大 104.8750。这些值沿用当次日志精度。有限值和非零检查用于确认后续距离计算的输入基本可用，语义质量与推荐效果需要专门实验。

Day 5 使用 `python study_outputs/scripts/check_rqvae_shapes.py` 对前 32 件商品做前向检查。输入从 `float16` 转为 `float32`。Encoder 输出 `[32, 32]`，三级 SID 矩阵为 `[32, 3]`，Decoder 重建输出为 `[32, 2560]`。`forward()` 与 `get_indices()` 返回的编号一致。本次模型从随机参数出发，实测用来验证数据流与张量形状。

证据为本地 `audit_embedding.py` 终端截图以及 Day 5 前向运行记录。
