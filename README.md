# MiniOneRec-Study｜生成式推荐系统复现与 Semantic ID 构建实验

![Python](https://img.shields.io/badge/Python-3.10%2F3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-orange)
![Transformers](https://img.shields.io/badge/Transformers-4.57.1-yellow)
![GPU](https://img.shields.io/badge/GPU-RTX%204090-green)
![Progress](https://img.shields.io/badge/Progress-DAY21%2F30-blue)

## 1. 项目简介

本项目基于开源生成式推荐框架 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)，围绕商品语义离散化、Semantic ID 构建、大语言模型监督微调及约束解码开展工程复现与自主实验分析。

使用 Amazon Industrial and Scientific 数据集，完成从商品 Embedding、残差量化、SID 质量评价到 Qwen2.5 单卡 SFT 和推荐效果评价的实验流程。

在基础复现之外，重点研究不同 Semantic ID 构建策略的编码质量、RQ-VAE 训练初期码本坍塌现象，以及 Sinkhorn 重分配在碰撞率、重建误差和编码成本之间的权衡。

**技术栈：** Python、PyTorch、Transformers、Qwen2.5、FAISS、RQ-VAE、K-means、Sinkhorn、Pandas、NumPy、Matplotlib、Linux、CUDA。

## 2. 核心实验成果

| 实验方向 | 实验成果 |
|---|---|
| 数据工程 | 完成45,324条交互记录对齐验证，无对齐异常 |
| 商品语义表示 | 基于3,686件商品、2,560维 Embedding 开展编码实验 |
| Tokenizer 扩展 | 新增560个 SID Token，全部通过编码与解码验证 |
| 多任务 SFT 数据 | 完成79,834条训练样本的数据审计 |
| 单卡 SFT | 基于 Qwen2.5-0.5B Base 完成96步 Pilot 训练 |
| 约束解码 | 100条测试样本、Beam Size 10，候选 SID 合法率100% |
| 容量约束量化 | 相较普通 RQ-Kmeans，原始碰撞率相对下降51.50% |
| RQ-VAE 训练诊断 | 最佳训练集碰撞率由99.56%降至9.33% |
| Sinkhorn 重分配 | 全量商品碰撞率由13.51%降至0.73% |
| 最终编码唯一性 | 3,686件商品全部获得唯一 SID |
| 编码长度 | 相较约束 RQ，需追加后缀的商品数减少91.36% |

> 上述结果分别来自生成式推荐 Pilot 和自主 SID 构建实验。自主 SID 尚未接入下游 SFT 进行推荐效果对照，不将编码质量改善直接等同于推荐准确率提升。

## 3. 系统技术架构

### 3.1 生成式推荐实验链路

```mermaid
flowchart TD
    A[商品 Embedding] --> B[上游预置 Semantic ID]
    B --> C[SID 质量与数据对齐检查]
    C --> D[Qwen2.5 Tokenizer 扩展]
    D --> E[多任务 SFT Dataset]
    E --> F[Label Masking 与动态 Padding]
    F --> G[单卡 SFT Pilot]
    G --> H[约束 Beam Search]
    H --> I[HR@K 与 NDCG@K 评价]
```

### 3.2 自主 Semantic ID 构建实验链路

```mermaid
flowchart TD
    A[商品 Embedding] --> B[FAISS RQ-Kmeans]
    A --> C[Constrained RQ-Kmeans]
    A --> D[RQ-VAE 自主训练]
    D --> E[码本坍塌诊断]
    E --> F[Raw SID]
    F --> G[Sinkhorn 局部重分配]
    G --> H[组内后缀去重]
    B --> I[四策略综合评价]
    C --> I
    H --> I
    I --> J[碰撞率与码本均衡性]
    I --> K[重建误差与泛化能力]
```

## 4. 商品表示与 SFT 数据工程

### 4.1 商品表示及数据对齐

| 指标 | 实验结果 |
|---|---:|
| 商品数量 | 3,686 |
| Embedding 维度 | 2,560 |
| 异常商品向量数 | 0 |
| 预置 SID 覆盖率 | 100% |
| 不同预置 SID 数量 | 3,670 |
| 预置 SID 碰撞率 | 0.4341% |
| 交互记录对齐检查 | 45,324 |
| 对齐异常数 | 0 |

完成商品 ID、历史交互序列、目标商品及 Semantic ID 的一致性验证，并区分编码覆盖率与编码唯一性两个评价目标。

### 4.2 大语言模型词表扩展

基于 Qwen2.5-0.5B Base 完成真实模型加载及 SID Token 扩展。

| 指标 | 扩展前 | 扩展后 |
|---|---:|---:|
| Tokenizer 词表大小 | 151,665 | 152,225 |
| Embedding 矩阵形状 | 151936 × 896 | 152225 × 896 |
| 模型参数量 | 494,032,768 | 494,291,712 |

全部560个新增 SID Token 及3,686件商品的完整 SID 均通过编码与解码验证。

### 4.3 多任务 SFT 数据管线

| 训练任务 | 样本数量 | 有效监督 Token |
|---|---:|---:|
| 序列推荐 | 36,259 | 181,295 |
| 商品语义对齐 | 7,316 | 125,876 |
| 融合推荐 | 36,259 | 1,078,709 |
| 合计 | 79,834 | 1,385,880 |

验证多任务 Dataset、ConcatDataset、动态 Padding 和 Label Masking，确保 Prompt 与 Padding 位置不参与目标 Token 的损失计算。

融合推荐任务约占45.4%的训练样本，但提供约77.8%的有效监督 Token，为后续多任务权重设计及消融实验提供参考。

![Label Masking](study_outputs/day12/label_masking_visualization.png)

## 5. 单卡 SFT 与生成式推荐评价

### 5.1 SFT Pilot

在 RTX 4090 24GB 环境下，使用 Qwen2.5-0.5B Base 完成小规模监督微调。

| 配置或指标 | 实验结果 |
|---|---:|
| 训练样本 | 384 |
| 验证样本 | 128 |
| 训练轮数 | 1 |
| 优化器步数 | 96 |
| 初始验证 Loss | 14.6138 |
| 训练后验证 Loss | 11.4796 |

完成模型参数更新、Checkpoint 保存与恢复验证，以及训练 Loss、学习率、梯度范数和显存占用分析。

![SFT Training Curve](study_outputs/day14/sft_training_curve.png)

### 5.2 约束解码与推荐评价

基于训练后的 Pilot Checkpoint，使用合法 SID 前缀约束和 Beam Search 开展100条测试样本的推荐评价。

| 指标 | K=1 | K=3 | K=5 | K=10 |
|---|---:|---:|---:|---:|
| HR@K | 0.0200 | 0.0500 | 0.0500 | 0.0500 |
| NDCG@K | 0.0200 | 0.0363 | 0.0363 | 0.0363 |

- Beam Size：10。
- 候选 SID 合法率：100%。
- 重复候选比例：0%。

![Recommendation Metrics](study_outputs/day16/recommendation_metrics.png)

本实验用于验证 SFT、约束解码和推荐评价链路的可执行性。由于训练规模和测试规模较小，不将结果作为充分训练模型的最终推荐性能。

详细结果见 [DAY16 推荐评价报告](study_outputs/day16/evaluation_report.md)。

## 6. 四种 Semantic ID 构建策略对照

基于相同的3,686件商品及原始 Embedding，对以下四种策略进行描述性实验对照：

- 上游预置 Semantic ID。
- FAISS RQ-Kmeans。
- Constrained RQ-Kmeans。
- 自主训练 RQ-VAE，结合 Sinkhorn 重分配与后缀去重。

### 6.1 核心实验结果

| 指标 | 预置 SID | FAISS RQ | Constrained RQ | RQ-VAE |
|---|---:|---:|---:|---:|
| 训练商品数 | 未知 | 3,686 | 3,686 | 2,048 |
| 评价商品数 | 3,686 | 3,686 | 3,686 | 3,686 |
| 商品覆盖率 | 100% | 100% | 100% | 100% |
| Raw 碰撞率 | N/A | 20.81% | **10.09%** | 13.51% |
| Sinkhorn 后碰撞率 | N/A | N/A | N/A | 0.73% |
| 最终碰撞率 | 0.43% | 20.81% | **0%** | **0%** |
| Raw 重建 MSE | N/A | 0.234220 | **0.227343** | 0.260603 |
| 最终重建 MSE | N/A | 0.234220 | **0.227343** | 0.290044 |
| 后缀商品数量 | 0 | 0 | 625 | 54 |
| 最终平均 SID 长度 | 3.0000 | 3.0000 | 3.1696 | 3.0147 |

碰撞率定义为：

`Collision Rate = (N - U) / N`

其中 N 为商品总数，U 为不同完整 SID 数量。

![Collision Comparison](study_outputs/day21/figures/collision_comparison.png)

### 6.2 容量约束与码本均衡性

Constrained RQ-Kmeans 将各层簇大小限制在相近范围，在本次实验中降低了码本使用频率的不均衡程度。

| 指标 | FAISS RQ | Constrained RQ |
|---|---:|---:|
| 原始碰撞率 | 20.8085% | 10.0922% |
| 第二层最大簇大小 | 631 | 15 |
| 第二层频数 CV | 3.6240 | 0.0597 |
| 重建 MSE | 0.234220 | 0.227343 |

![Codebook CV](study_outputs/day21/figures/codebook_cv.png)

由于底层聚类实现和初始化配置存在差异，不将全部指标改善严格归因于容量约束本身。

### 6.3 原始向量重建能力

![Reconstruction Comparison](study_outputs/day21/figures/reconstruction_comparison.png)

不同方法在编码唯一性、码本均衡性及原始向量重建能力方面存在差异，不能仅依据单一指标判断整体模型优劣。

## 7. RQ-VAE 自主训练与码本坍塌诊断

自主训练三层 RQ-VAE，各层码本容量256，量化隐空间维度32，模型参数量16,112,032。

初始 Pilot 训练出现严重编码集中，2,048件商品仅获得9种不同 SID。

在保持模型结构、学习率及训练数据一致的情况下，开展不同训练预算的探索性对照实验。

| 训练轮数 | 优化器步数 | 最佳碰撞率 | 不同 SID 数量 |
|---|---:|---:|---:|
| 5 | 20 | 99.5605% | 9 |
| 100 | 400 | 87.6953% | 252 |
| 1000 | 4000 | **9.3262%** | **1857** |

![RQ-VAE Collision Convergence](study_outputs/day21/figures/rqvae_collision_convergence.png)

通过观察训练损失和碰撞率变化，发现增加训练预算后，模型编码多样性逐步恢复。

选取第940轮最佳碰撞率 Checkpoint，完成模型权重严格加载、优化器状态核验、码本利用率及重建误差复现。

该模型在训练商品上的固定模型重建 MSE 为0.120206。

本实验支持训练不充分是初期严重编码集中的可能原因之一，但尚未开展多随机种子及学习率消融实验。

## 8. Sinkhorn 重分配与编码唯一性

基于已训练 RQ-VAE，对全部3,686件商品进行最近邻量化编码，再针对碰撞组开展末层码本 Sinkhorn 局部重分配。

实验全过程保持模型权重不变，并通过哈希验证。

| 指标 | Raw | Reassigned | Final |
|---|---:|---:|---:|
| 不同 SID 数量 | 3188 | 3659 | 3686 |
| 碰撞率 | 13.5106% | 0.7325% | 0% |
| 重复增量 | 498 | 27 | 0 |
| 最大碰撞组大小 | 20 | 2 | 1 |
| 重建 MSE | 0.260603 | 0.290044 | 0.290044 |
| 平均 SID 长度 | 3.0000 | 3.0000 | 3.0147 |

![Sinkhorn Reassignment](study_outputs/day21/figures/sinkhorn_history.png)

主要实验发现：

- Sinkhorn 使重复编码增量相对减少94.58%，但重建 MSE 增加11.30%。
- 局部重分配不保证全局碰撞率单调下降，也不保证全局码本使用更加均衡。
- 仅对54件剩余碰撞商品追加组内序号，即实现全量编码唯一性。
- 相较 Constrained RQ 的后缀处理方案，额外后缀商品数量减少91.36%。

### 未见商品泛化评价

| 商品集合 | 商品数量 | Raw 重建 MSE |
|---|---:|---:|
| 已见商品 | 2048 | 0.120206 |
| 未见商品 | 1638 | 0.436143 |

RQ-VAE 能够为未参与训练的商品生成合法编码，但未见商品重建 MSE 约为已见商品的3.63倍，存在明显的重建泛化差距。

完整实验结果及14张实验图见：

**[第三阶段完整实验报告](study_outputs/day21/stage3_experiment_report.md)**

## 9. 实验环境与工程实践

| 环境 | 配置 |
|---|---|
| 本地 CPU | Intel Core i5-1135G7 |
| 本地内存 | 约16 GB |
| 云端 GPU | NVIDIA RTX 4090 24GB |
| Python | 3.10 / 3.11 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.57.1 |
| FAISS CPU | 1.14.3 |
| K-means-constrained | 0.9.1 |
| 操作系统 | Windows / Linux |

工程实践包括：

- Conda 环境隔离、云端 GPU 环境配置与持久化存储验证。
- 模型 Checkpoint 保存、恢复及优化器参数引用检查。
- 训练数据与商品 ID 对齐、文件 SHA256 校验、模型权重保护。
- ANSI 控制字符清洗及训练日志结构化解析。
- 使用统一统计口径完成四策略指标汇总和可视化。

## 10. 个人实验脚本与成果目录

```text
study_outputs/
├── day01–day07/   商品表示、SID 质量与数据对齐
├── day08–day12/   GPU 环境、Tokenizer 与多任务 Dataset
├── day13–day16/   SFT Pilot、约束解码与推荐评价
├── day17/         FAISS RQ-Kmeans
├── day18/         Constrained RQ-Kmeans
├── day17_18/      残差聚类对照实验
├── day19/         RQ-VAE 训练与 Checkpoint 验证
├── day20/         SID 导出、Sinkhorn 与后缀去重
├── day21/         四策略综合分析、图表与实验报告
└── scripts/       个人实验、验证与分析脚本
```

### 主要实验脚本

| 脚本 | 功能 |
|---|---|
| `analyze_sid.py` | 预置 SID 质量分析 |
| `validate_sid_alignment.py` | 商品 ID 与 SID 对齐验证 |
| `day11_tokenizer_audit.py` | Tokenizer 扩展验证 |
| `day12_dataset_audit.py` | 多任务训练数据审计 |
| `run_sft_pilot.sh` | 单卡 SFT Pilot |
| `verify_sft_weights.py` | SFT 模型权重验证 |
| `run_eval_100.sh` | 小规模约束解码评价 |
| `day16_evaluation_audit.py` | 推荐评价结果审计 |
| `analyze_rqkmeans.py` | FAISS RQ 编码质量分析 |
| `run_constrained_rqkmeans.py` | 容量约束残差聚类 |
| `analyze_constrained_rqkmeans.py` | 约束 RQ 质量分析 |
| `prepare_rqvae_data.py` | RQ-VAE 训练数据准备 |
| `inspect_gpu_rqvae_checkpoint.py` | GPU Checkpoint 独立验证 |
| `export_rqvae_sid.py` | 全量 SID 导出及碰撞处理 |
| `analyze_rqvae_training.py` | 训练日志解析及收敛分析 |
| `compare_sid_strategies.py` | 四策略综合评价与绘图 |

全部个人实验脚本位于 [study_outputs/scripts](study_outputs/scripts/)。

### 复现说明

实验基于固定的上游源码版本开展，个人实验代码主要保存在 `study_outputs` 中。

部分脚本使用 RunPod 的 `/workspace` 路径，运行前需根据实际环境调整数据、模型及输出路径。

本仓库不提交训练权重、完整原始交互样本、缓存及大型数值中间文件。复现实验时，需要根据上游数据说明及实验配置准备原始数据，并重新生成相关编码矩阵、码本和训练日志。

## 11. 当前进度与实验局限

- [x] 商品 Embedding 与 Semantic ID 质量分析
- [x] 多任务 SFT Dataset 与 Tokenizer 扩展
- [x] 单卡 SFT Pilot 与 Checkpoint 验证
- [x] 约束 Beam Search 与 HR/NDCG 评价
- [x] FAISS RQ-Kmeans 与容量约束 RQ
- [x] RQ-VAE 自主训练及码本坍塌诊断
- [x] Sinkhorn 重分配及 SID 唯一性保障
- [x] 四策略综合评价及实验报告
- [ ] SASRec 序列推荐基线
- [ ] 不同 SID 策略的下游推荐效果对照
- [ ] 多任务训练消融实验
- [ ] GRPO 强化学习实验

当前实验的主要局限：

1. SFT Pilot 的训练和测试规模较小。
2. 四策略训练数据规模与初始化配置并不完全一致。
3. 尚未开展多随机种子的重复实验。
4. 预置 SID 的完整训练配置及码本容量未知。
5. 自主 SID 的编码质量改善尚未通过下游推荐实验验证。

## 12. 项目来源与致谢

上游项目：[AkaliKong/MiniOneRec](https://github.com/AkaliKong/MiniOneRec)

固定源码版本：

`0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`

本仓库为个人学习、工程复现与自主实验分析项目。原始模型及训练框架来自上游项目，个人贡献主要包括数据审计、实验脚本、训练诊断、SID 构建质量评价、工程问题排查及实验结果分析。

感谢原项目作者及开源社区的贡献，保留并遵循上游项目许可协议。