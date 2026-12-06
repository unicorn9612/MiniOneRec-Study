# MiniOneRec-Study｜基于 Semantic ID 的生成式推荐系统复现

## 1. 项目简介

本项目基于开源生成式推荐框架 MiniOneRec，围绕商品语义离散化、Semantic ID 质量分析、大语言模型词表扩展及多任务 SFT 数据管道开展复现与实验分析。

使用 Amazon Industrial and Scientific 数据集，完成从商品文本表征、残差量化机制验证到 LLM 训练样本构建的工程流程。

**技术栈：** Python、PyTorch、Transformers、Hugging Face Datasets、RQ-VAE、Pandas、NumPy、Matplotlib、Linux、CUDA。

## 2. 技术路线

```mermaid
flowchart TD
    A[商品文本] --> B[商品 Embedding]
    B --> C[RQ-VAE 残差量化]
    C --> D[Semantic ID]
    D --> E[SID 质量与数据对齐检查]
    E --> F[Qwen2.5 Base 词表扩展]
    F --> G[多任务 Dataset 构建]
    G --> H[Label Masking 与动态 Padding]
    H --> I[SFT 训练与推荐评估：待完成]
```

当前实验使用上游项目提供的预置商品向量和 SID，已完成 RQ-VAE 前向验证，尚未重新训练 RQ-VAE。

## 3. 商品表征与 SID 质量分析

对商品 Embedding、完整 SID 碰撞、分层编码分布及用户交互数据开展系统审计。

| 实验指标 | 实验结果 |
|---|---:|
| 商品数量 | 3,686 |
| Embedding 维度 | 2,560 |
| 异常向量数量 | 0 |
| 商品 SID 覆盖率 | 100% |
| 唯一完整 SID | 3,670 |
| 完整 SID 碰撞率 | 0.4341% |
| SID 冲突组 | 15 |
| 全量交互对齐检查 | 45,324 条 |
| 交互对齐异常 | 0 |

使用 32 件真实商品开展 RQ-VAE 前向验证，检查三级残差量化、重建张量形状及两条取码路径的一致性。

![SID质量分析](study_outputs/day07/week01/sid_quality_summary.png)

完整 SID 碰撞率定义为 1 − 唯一完整 SID 数 / 有效 SID 商品数。

结果表明，编码覆盖率与编码唯一性需要分别评价。各量化层实际码本容量尚待核实，因此暂不报告正式的码本利用率。

## 4. 大语言模型词表扩展

基于 Qwen2.5-0.5B Base，在 RTX 4090 环境完成真实模型加载及 SID Token 扩展。

| 指标 | 扩展前 | 扩展后 |
|---|---:|---:|
| Tokenizer 词表大小 | 151,665 | 152,225 |
| Embedding 矩阵形状 | [151936, 896] | [152225, 896] |
| 模型参数量 | 494,032,768 | 494,291,712 |

- 新增560个 SID Token。
- 全部560个 SID Token 编解码验证通过。
- 全部3,686件商品完整 SID 编解码验证通过。
- 输入 Embedding、输出词表矩阵及 Token ID 范围检查通过。

模型原有 Embedding 矩阵包含271个额外词表位置，因此新增560个 Token 实际增加289行 Embedding，模型参数量增加258,944。

## 5. 多任务 SFT 数据管道

```mermaid
flowchart TD
    A[用户历史 SID] -->|SidSFTDataset| B[目标商品 SID]
    A -->|FusionSeqRecDataset| C[目标商品标题]
    B <-->|SidItemFeatDataset| C
```

三种 Dataset 分别提供序列行为学习、商品语义对齐以及行为与内容融合的监督信号。

| 训练任务 | 样本数量 | 平均长度 | 有效监督Token |
|---|---:|---:|---:|
| 序列推荐 | 36,259 | 98.85 | 181,295 |
| 商品语义对齐 | 7,316 | 85.88 | 125,876 |
| 融合推荐 | 36,259 | 127.60 | 1,078,709 |
| 合计 | 79,834 | — | 1,385,880 |

完成全部训练样本的字段对齐、Token ID 范围、监督标签和真实目标一致性检查。

使用 ConcatDataset、Hugging Face Dataset 及 Data Collator 完成多任务数据合并、随机打乱和动态 Padding 验证。

![真实Label Masking](study_outputs/day12/label_masking_visualization.png)

实际 Batch 张量形状为 [4,104]，Padding 与 Prompt 位置的 labels 均为 -100，目标回答及有效 EOS 保留监督标签。

### 实验发现

融合推荐任务约占45.4%的训练样本，但提供了77.8%的有效监督 Token。样本数量比例与有效监督比例存在明显差异，为后续多任务消融实验及任务权重设计提供依据。

## 6. 工程问题与优化

- 完成 RunPod GPU 实例迁移及持久化存储恢复验证。
- 解决 Hugging Face 高速下载配置与缺失依赖问题。
- 完成真实 GPU 张量计算及 BF16 支持验证。
- 通过14项上游 Dataset 单元测试。
- 优化全量样本验证脚本，将 Tokenizer 词表大小获取移出循环，避免逐 Token 重复调用。

优化前，全量验证运行超过20分钟仍未完成；优化后，三个 Dataset 的逐样本验证循环合计约4秒。由于优化前运行未完成，不报告精确加速倍数。

## 7. 实验环境

| 环境 | 配置 |
|---|---|
| GPU | NVIDIA RTX 4090 24GB |
| Python | 3.10.22 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.57.1 |
| Accelerate | 1.10.1 |
| Datasets | 4.2.0 |
| Matplotlib | 3.10.9 |

完整环境记录见 study_outputs/day10/package_versions.txt。

## 8. 个人实验脚本

个人复现、分析与验证代码集中在 study_outputs/scripts/。

| 脚本 | 功能 |
|---|---|
| audit_amazon_data.py | Amazon数据审计 |
| audit_embedding.py | 商品向量分析 |
| check_rqvae_shapes.py | RQ-VAE前向与张量形状验证 |
| analyze_sid.py | SID质量分析 |
| validate_sid_alignment.py | 商品与SID数据对齐 |
| check_sid_dataset_behavior.py | Dataset行为验证 |
| day11_tokenizer_audit.py | LLM词表扩展及Embedding验证 |
| day12_dataset_preview.py | 真实训练样本检查 |
| day12_dataset_audit.py | 全量样本与Batch验证 |

详细实验日志、统计表、可视化图表及复现说明保存在 study_outputs/day01 至 day12。

DAY11、DAY12 脚本目前采用 RunPod 路径配置，运行前需准备对应数据、模型缓存及扩展后的 Tokenizer，并根据实际环境调整路径。

## 9. 当前进度与后续工作

- [x] Amazon 数据审计与商品 Embedding 分析
- [x] RQ-VAE 前向验证及残差量化分析
- [x] 预置 SID 质量与碰撞分析
- [x] 全量交互数据对齐验证
- [x] 云端 GPU 环境与依赖验证
- [x] Qwen2.5 Base 词表扩展
- [x] 多任务 SFT 数据管道验证
- [ ] 单卡 SFT Pilot
- [ ] 约束解码与 HR@K、NDCG@K 评估
- [ ] 不同 SID 构建策略对照
- [ ] 多任务消融实验与 SASRec 基线比较

目前已完成模型适配与训练数据准备，尚未进行正式 SFT 训练，不报告未经验证的推荐效果指标。

## 10. 项目来源

上游项目：https://github.com/AkaliKong/MiniOneRec

固定版本：0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1

本仓库为个人学习、工程复现及实验分析项目。原始模型与训练框架来自上游项目，个人贡献主要为数据审计、实验验证脚本、工程问题排查及实验结果分析。保留并遵循上游项目许可证。