# MiniOneRec 学习项目｜Amazon 数据审计与 SID 质量分析

第一周完成了从 Amazon 交互数据到生成式推荐样本的数据链路梳理和质量验证。使用 MiniOneRec 提供的 **Industrial and Scientific** 类目处理后数据、商品向量和预置 Semantic ID（SID）。

传统推荐通常对候选商品打分。MiniOneRec 将商品映射为多级离散 SID，把预测下一个商品转换为生成目标 SID。项目的数据链路和模块关系见 [repo_map.md](repo_map.md)。

## 数据与方法

商品文本经预训练文本模型编码并池化，得到商品 Embedding。RQ-VAE 可以在潜在空间中逐级量化，用各级编号组成 SID。交互 CSV 再按商品 ID 接入历史和目标 SID，由 Dataset 构造成 Prompt 与监督标签。

审计分三步。先检查商品向量的形状、有限值和零向量。再统计预置 SID 的覆盖率、完整编码碰撞和各层频数。最后按交互记录逐行核对历史顺序和目标 SID，并检查元数据和编码格式。

## 已验证结果

| 项目 | 结果 |
|---|---|
| 商品向量 | 3,686 个商品、2,560 维，NaN、Inf 和全零向量均为 0 |
| RQ-VAE 前向检查 | 32 件真实商品，得到 `[32, 3]` 的 SID 矩阵，两条取码路径编号一致 |
| 商品目录和训练交互覆盖率 | 3,686 / 3,686，训练交互中出现的 3,647 个不同商品也全部能匹配到格式正确的 SID |
| 预置完整 SID 碰撞 | 3,670 个唯一 SID，15 个冲突组涉及 31 件商品，重复增量为 16，碰撞率 0.4341% |
| 分层编码分布 | 第 1–3 层分别出现 48、256、256 种，Top 5 占比分别为 22.60%、5.13%、8.46% |
| 真实交互对齐 | train、valid、test 共 45,324 行，0 条异常 |
| 仓库数据测试 | 14 项通过 |

![SID 质量总图](sid_quality_summary.png)

碰撞率定义为 `1 - 唯一完整 SID 数 / 有 SID 的商品数`。覆盖率使用各自待检查的商品集合做分母。交互对齐按行及历史位置检查，允许两个不同商品在预置索引中共用同一个完整 SID。

## 复现与材料

把审计脚本放在项目的 `study_outputs/scripts/`，在仓库根目录运行：

```bash
python study_outputs/scripts/check_rqvae_shapes.py
python study_outputs/scripts/analyze_sid.py
python study_outputs/scripts/validate_sid_alignment.py
python data_test.py -v
```

交互数据审计见 [amazon_data_audit.csv](amazon_data_audit.csv)，向量信息见 [embedding_audit.md](embedding_audit.md)，SID 质量结果见 [sid_quality_metrics.csv](sid_quality_metrics.csv)，真实对齐见 [sid_alignment_report.md](sid_alignment_report.md)。

数据和代码来自 [MiniOneRec 公开仓库](https://github.com/AkaliKong/MiniOneRec)。第一周结果以本地运行日志及已有审计表为准。

## 后续工作

核对生成这份预置 SID 的原始编码及匹配码本配置，再计算正式的码本利用率和导出处理前的碰撞率。下一阶段做 SID 构建策略对照，再开展 SFT 和离线推荐评估。细项见 [risk_list.md](risk_list.md)。
