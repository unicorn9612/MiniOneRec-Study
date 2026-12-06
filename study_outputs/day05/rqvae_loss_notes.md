# Day 5｜RQ-VAE 损失函数拆解

总损失为 `loss_total = loss_recon + quant_loss_weight * rq_loss`。重建损失在原始商品向量空间里算，量化损失在各级量化器的输入空间里算。

## 1. 重建损失

在 `rq/models/rqvae.py` 的 `compute_loss()` 中，默认用 `F.mse_loss(out, xs, reduction='mean')`，也支持 L1 损失。`xs` 是原始商品 Embedding，`out` 是 Decoder 的重建结果，两者都是 `[B, D]`。

Decoder 的输入是各级选出的码本向量之和 `x_q`。通过比较 `out` 和 `xs`，重建损失鼓励量化后的表示保留有助于恢复原始 Embedding 的信息。训练目标来自输入本身。

## 2. 单级量化损失

`rq/models/vq.py` 中的源码如下。

```python
commitment_loss = F.mse_loss(x_q.detach(), x)
codebook_loss = F.mse_loss(x_q, x.detach())
loss = codebook_loss + self.beta * commitment_loss
```

此处 `x` 是当前级的输入。第一级收到 Encoder 输出，后续级收到残差。`x_q` 是本级查表选中的向量。`.detach()` 保留数值，同时截断该项的梯度。

| 损失 | 暂时固定的一边 | 梯度传向 |
|---|---|---|
| `codebook_loss` | 当前级输入 `x` | 选中的码本行，推动这行向输入靠近 |
| `commitment_loss` | 选中的向量 `x_q` | 当前级输入 `x` 的计算路径。以第一级为例，这条路径通向 Encoder |

例如当前输入为 `[2.3, 1.2]`，选中的向量为 `[2, 1]`，两项 MSE 都是 `0.065`。两个目标用的是同一对数，分别指定哪边接收梯度。`beta` 控制单级损失中承诺损失的权重。`rq.py` 将各级损失取平均得到 `rq_loss`，外层的 `quant_loss_weight` 再控制整项量化损失的权重。

## 3. 重建误差怎样传回 Encoder

在计算完上述单级损失后，`vq.py` 执行 `x_q = x + (x_q - x).detach()`。这叫直通估计（STE）。前向算出来的仍是选中的码本向量。反向时，括号里的整项看作常数，量化器输出对外侧 `x` 的局部导数按恒等映射处理。重建损失经 Decoder 传回来的梯度可以沿该路径到达 Encoder，码本则可通过前面单独计算的 `codebook_loss` 获得梯度。

手算例子中，第一级输入 `[2.3, 1.2]` 查表选中 `[2, 1]`，所以送入后续计算的值仍是 `[2, 1]`。如果这条路径收到的梯度是 `[0.4, -0.2]`，传给本级输入的梯度就是 `[0.4, -0.2]`。优化器更新 Encoder 参数后，同一商品下次经过 Encoder 时可能得到不同的输出。
