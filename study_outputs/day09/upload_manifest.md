# DAY9 — 文件部署清单与存储规划（Upload Manifest）

记录日期：2026-12-06。以下为云端实际定位到的文件与规划路径，并非独立的上传传输日志；未记录的上传方式、时间及校验和不作补填。

## 1. 项目与环境

| 对象 | 云端路径 | 状态 |
|---|---|---|
| 源码 | `/workspace/MiniOneRec` | 已验证 commit |
| Conda | `/workspace/miniconda3` | 已恢复 |
| 实验环境 | `/workspace/miniconda3/envs/minionerec` | 已激活 |
| 阶段成果 | `/workspace/MiniOneRec/study_outputs` | 已存在；DAY11/12 已生成新成果 |
| 持久化测试 | `/workspace/storage_test.txt` | 内容已核对 |

## 2. Industrial and Scientific 数据

以下路径均相对于 `/workspace/MiniOneRec/`，已在终端定位；DAY11/12 实际读取了 SID index、item metadata 与训练 CSV。

| 文件 | 路径 |
|---|---|
| 商品 SID | `data/Amazon/index/Industrial_and_Scientific.index.json` |
| 商品元数据 | `data/Amazon/index/Industrial_and_Scientific.item.json` |
| 商品 Embedding | `data/Amazon/index/Industrial_and_Scientific.emb-qwen-td.npy` |
| 训练集 | `data/Amazon/train/Industrial_and_Scientific_5_2016-10-2018-11.csv` |
| 验证集 | `data/Amazon/valid/Industrial_and_Scientific_5_2016-10-2018-11.csv` |
| 测试集 | `data/Amazon/test/Industrial_and_Scientific_5_2016-10-2018-11.csv` |

Office Products 的对应 JSON、NPY 和 train/valid/test CSV 亦已定位，本阶段未用于真实模型数据验证。未重新核验 NPY 内容及验证/测试 CSV 的全部记录。

## 3. 模型与实验目录

| 路径 | 内容与状态 |
|---|---|
| `/workspace/hf_cache` | HF_HOME；Qwen/Qwen2.5-0.5B 已下载并成功离线复用 |
| `/workspace/checkpoints/day11_extended_tokenizer` | 560 个新增 SID Token 的 Tokenizer，已保存并在 DAY12 成功复用 |
| `/workspace/checkpoints` | 后续模型和训练检查点目录；尚未正式 SFT |
| `/workspace/data` | 预留数据目录 |
| `/workspace/logs` | 预留日志目录 |
| `/workspace/sid_variants` | 预留 SID 策略目录 |
| `/workspace/experiment_results` | 预留实验结果目录 |

DAY11 未保存完整扩展模型权重。后续训练需使用同一 Base revision 与排序后的 SID Token 重新扩展模型，或明确加载匹配的模型与 Tokenizer。

## 4. 备份与 GitHub 发布

```bash
cd /workspace/MiniOneRec
tar -czf /workspace/minionerec_stage2_outputs.tar.gz study_outputs
tar -tzf /workspace/minionerec_stage2_outputs.tar.gz
```

通过 JupyterLab 下载该归档，解压后与本地成果合并。下载是否成功未独立核验。归档不包含 HF 缓存、Conda 环境、原始数据或单独保存的扩展 Tokenizer。公开仓库应仅提交经审查的个人脚本、精选报告、图表及环境配置；排除模型权重、缓存、原始数据及凭据，并遵守上游许可证与数据使用条件。
