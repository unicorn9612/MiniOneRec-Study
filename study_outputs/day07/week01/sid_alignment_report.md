# Day 7｜真实 Amazon 交互的 SID 对齐验证

本报告根据本地终端结果归档。类目为 Industrial and Scientific。运行命令为 `python study_outputs/scripts/validate_sid_alignment.py`，未设置抽样上限。索引与元数据分别来自类目对应的 `.index.json` 和 `.item.json`。

| 数据划分 | 检查交互行 | 通过行 | 异常行 |
|---|---:|---:|---:|
| train | 36,259 | 36,259 | 0 |
| valid | 4,532 | 4,532 | 0 |
| test | 4,533 | 4,533 | 0 |
| 合计 | 45,324 | 45,324 | 0 |

脚本按位置核对历史商品 ID 与历史 SID，并核对目标 SID、商品元数据是否可查以及编码层数与顺序。索引为三级，结构异常索引条目为 0。本地脚本把明细写入 `study_outputs/week01/sid_alignment_issues.csv`。

另一次独立检查是在本地执行 `python data_test.py -v`。该命令运行了 **14 项仓库测试**，最终为 `OK`。这组测试使用模拟分词器及临时样本，其中 Dataset 初始化测试检查了样本数与 `inputs` 属性。真实文件的逐行结论来自上面的对齐脚本。

零对齐异常说明 CSV 与预置映射一致。Day 6 另行测得 15 个 SID 冲突组，原因是不同商品可以在同一个预置映射下共享完整 SID。
