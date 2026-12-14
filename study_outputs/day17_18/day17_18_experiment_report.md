# MiniOneRec DAY17–18 联合实验报告

## 1. 实验目标

在 Amazon Industrial_and_Scientific 商品目录上比较普通 FAISS RQ 与 Constrained RQ-Kmeans 的编码均衡性、原始 SID 碰撞、最终标识唯一性及向量重建误差。本文依据实际终端日志整理，不包含下游推荐效果实验。

## 2. 实验环境与控制条件

- Windows 本地 CPU：Intel i5-1135G7，4 核 8 线程，15.79 GB RAM；独立 Conda 环境 minionerec_cpu，Python 3.11 系列。
- NumPy 2.4.6、FAISS 1.14.3、Polars 2.2.0；完整依赖见 package_versions.txt。
- 固定作者源码 Commit：`0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`；本地 HEAD：`babfd66523b1eecb5d354ea00965347e802fbf3e`。两核心脚本 git diff 无输出。
- 共同输入：3686 × 2560 商品 Embedding，原始 float16，训练转换为 float32；NaN、Inf、全零向量均为 0。
- Embedding SHA256：`91a1c875e4b009f3a07b5febf00c2ef62a3813a55cfe873b825e18e32df1dd0b`。
- 原始 SID SHA256：`53f1aefbe8b8aa774326c122606c6525300c5a325e7b78817739d465aeb335f8`。
- 两组均使用三层、每层256个码本中心。独立验证确认原始文件未被覆盖。

| 参数 | DAY17 | DAY18 |
|---|---|---|
| 方法 | FAISS ResidualQuantizer | KMeansConstrained 逐层残差聚类 |
| 容量限制 | 无 | 每簇13–15件 |
| 随机种子 | FAISS 内部默认，未显式统一 | 42（基础种子） |
| 迭代次数 | FAISS 默认 | 每次初始化至多100 |
| 初始化次数 | FAISS 默认 | 3 |
| 搜索/资源配置 | max_beam_size=1，4线程 | n_jobs=1，2线程 |
| 后处理 | 不启用 Sinkhorn，不追加去重后缀 | 编码加1，重复组追加组内序号 |

## 3. 运行与工程验证

小规模测试通过：FAISS 位解包、8位编码、码本提取、模型保存及重载；约束聚类容量、多层重建一致性、Polars 去重。

DAY17 全量训练成功，模型重载、JSON 重新编码一致性及 FAISS 重建一致性均通过。FAISS 提示3686个样本低于256中心对应的9984建议训练样本数；这是警告而非训练失败。

DAY18 训练耗时113.60秒，三层均满足13–15件容量。作者程序在保存 NPY、NPZ 和 JSON 后，因 Polars 2.2.0 已移除 GroupBy.count 而在最后统计环节异常退出。独立分析脚本绕过该接口，重新验证文件完整性、逐商品后缀、容量和 MSE，全部通过。没有重新训练或修改作者源码；运行时仅调整 n_jobs=1。

## 4. 总体质量结果

| 指标 | 预置 SID（参考） | DAY17 | DAY18 |
|---|---:|---:|---:|
| 商品数 | 3686 | 3686 | 3686 |
| 不同原始 SID 数 | 未知 | 2919 | 3314 |
| 不同最终 SID 数 | 3670 | 2919 | 3686 |
| 原始碰撞组数 | 未知 | 455 | 253 |
| 原始重复增量 | 未知 | 767 | 372 |
| 原始涉及碰撞商品数 | 未知 | 1222 | 625 |
| 原始最大碰撞组 | 未知 | 22 | 10 |
| 原始碰撞率 | 未知 | 20.8085% | 10.0922% |
| 最终碰撞率 | 0.4341% | 20.8085% | 0% |
| 最终平均 SID 长度 | 3 | 3 | 3.16956 |
| 重建 MSE | 未知 | 0.2342203131 | 0.2273429233 |

预置 SID 的已导出映射有15个重复组、16个重复增量、31件涉及碰撞商品；其原始量化及后处理配置未确认，因此不将这些统计冒充原始量化指标。

碰撞率定义为 (N-U)/N；涉及碰撞商品比例为 A/N，两者不可混淆。DAY17 和 DAY18 分别验证 A=D+G，即 1222=767+455、625=372+253。

## 5. 编码均衡性

| 层 | DAY17 簇范围 | DAY18 簇范围 | DAY17 CV | DAY18 CV | DAY17 归一化熵 | DAY18 归一化熵 |
|---|---|---|---:|---:|---:|---:|
| 1 | 1–62 | 13–15 | 0.722801 | 0.060047 | 0.953809 | 0.999669 |
| 2 | 1–631 | 13–15 | 3.623996 | 0.059732 | 0.659403 | 0.999672 |
| 3 | 1–453 | 13–15 | 2.288729 | 0.061901 | 0.830205 | 0.999648 |

两组各层均使用全部256个中心，利用率100%，平均簇大小14.398438。第二层 CV 相对下降约98.35%。CV=簇大小总体标准差/均值；归一化熵=-Σp log2(p)/log2(K)。单层利用率不能替代均衡性指标；边际分布均衡也不保证联合 SID 唯一。

## 6. 重建误差

| 阶段 | DAY17 MSE | DAY18 MSE |
|---|---:|---:|
| 初始 | 3.326168 | 3.326168 |
| 第一层 | 0.338038 | 0.332887 |
| 第二层 | 0.281695 | 0.267257 |
| 第三层 | 0.234220 | 0.227343 |

以原始向量及保存的原始编码、对应码本计算 MSE，不使用加1后的编号或去重后缀进行重建。累计误差降幅分别为92.9583%和93.1650%。本次约束策略最终 MSE 相对下降约2.94%，不构成容量约束必然降低误差的证明。

## 7. 去重与结论

DAY18 原始碰撞率由20.8085%降至10.0922%，绝对下降约10.72个百分点，相对下降51.50%。碰撞组从455降至253，最大组从22降至10。最终去重使3686件商品均拥有唯一 SID，其中3061件长度3、625件长度4；平均长度增加约5.65%。第四位置是组内排名而非量化码本，不参与重建。实际模型 Token 数和推理成本仍需验证。

在本次固定目录、Embedding、层数及容量的对照中，约束 RQ 的编码更均衡，原始碰撞率和重建 MSE 均低于普通 FAISS RQ。两种实现的初始化、停止条件、分配机制和随机种子并不一致，因此属于策略对照而非单因素因果实验。尚未验证新商品泛化、下游 HR/NDCG 或推荐效果提升；预置 SID 仅作参考。DAY19–21 按原计划继续，不需要在本阶段重新训练。

## 8. 本地归档索引

以 `study_outputs/` 为根目录：

- `day17/`：rqkmeans.log、quality_analysis.log、rqkmeans_config.json、rqkmeans.index.json、rqkmeans_codes.npy、rqkmeans_codebooks.npy、rqkmeans_quality.csv、rqkmeans_level_metrics.csv、rqkmeans_code_frequency.csv、rqkmeans_residual_mse.csv、rqkmeans_item_mse.csv；scratch 中保留原始 FAISS 模型及索引。
- `day18/`：constrained_rqkmeans.log、quality_analysis.log、constrained_config.json、constrained_index.json、constrained_codes.npy、constrained_codebooks.npz、constrained_sid_metrics.csv、constrained_level_metrics.csv、constrained_code_frequency.csv、constrained_residual_mse.csv、constrained_item_mse.csv；scratch 中保留原始输出和 Embedding 副本。
- `day17_18/`：strategy_comparison.csv、level_metrics_comparison.csv、residual_mse_comparison.csv、package_versions.txt、pip_check.log、python_version.txt、git_commit.txt、source_diff.txt、embedding_sha256.txt、baseline_sid_sha256.txt、smoke_test.faiss。
- `scripts/`：analyze_rqkmeans.py、run_constrained_rqkmeans.py、analyze_constrained_rqkmeans.py。

本报告依据用户提供的终端输出与文件列表编写，未直接读取本地 CSV 或二进制文件。暂不提交 GitHub，保留 scratch 及原始产物，待 DAY21 后统一整理。
