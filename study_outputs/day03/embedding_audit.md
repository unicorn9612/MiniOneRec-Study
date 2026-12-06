# 商品 Embedding 质量审计
- 文件路径: data/Amazon/index/Industrial_and_Scientific.emb-qwen-td.npy
- 维度 (N, D): （3686，2560）
- 异常值 (NaN/Inf): 0
- 向量范数: 均值约92.1875，分布见分布图。
- 全零向量: 0 个（说明所有商品都有对应的文本且成功被模型读取）。

## Masked Mean Pooling 理解
在文本转为向量的过程中，不同商品的描述长短不一。短文本会用 0 填充（Padding）到与最长文本相同的长度。如果直接求平均，0 也会被算进去，导致向量被拉低（稀释）。Masked Mean Pooling 利用 Attention Mask，把填充位置的值乘 0，只对真实文本求平均，保证了向量的纯粹性。