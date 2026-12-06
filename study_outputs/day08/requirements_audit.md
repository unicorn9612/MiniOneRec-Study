# 依赖审计

## 核心包及状态
| 包 | 原始要求 | 当前状态及作用 |
|---|---|---|
| torch | 2.6.0 | 2.6.0+cu124；张量、自动求导 |
| torchaudio | 2.6.0 | 已装匹配版；音频处理 |
| torchvision | 原文件注释 0.21.0 | 已装匹配版；视觉工具 |
| triton | 3.2.0 | PyTorch 安装带入；GPU 内核 |
| transformers | 4.57.1 | 已装；模型、Tokenizer、Trainer |
| accelerate | 1.10.1 | 已装；设备和训练管理 |
| datasets | 4.2.0 | 已装；数据集处理 |
| bitsandbytes | 0.48.1 | 已补装；低精度优化器、量化 |
| numpy | 1.26.3 | 已装；数值计算 |
| pandas | 2.2.2 | 已装；CSV 处理 |
| scipy | 1.14.0 | 已装；科学计算 |
| fire | 0.7.1 | 已装；命令行接口 |
| wandb | 0.22.2 | 已装；实验记录 |
| trl | 0.24.0 | 未装；RL 阶段再核对 |
| deepspeed | 0.18.0 | 未装；分布式训练 |
| torchrec | 0.6.0+cu118 | 未装；推荐组件 |
| fbgemm_gpu | 0.8.0+cu118 | 未装；高性能算子 |
| FAISS / k-means-constrained | 可选检查项 | 未装；向量检索、约束聚类 |

原始 requirements.txt 含 cu11 和 cu12 相关组件。两套库共存不必然冲突，但 TorchRec/FBGEMM 与当前 PyTorch/CUDA 的二进制兼容性尚未验证，不能盲目安装全部依赖。requirements-npu.txt 属于昇腾环境，未安装。

## 安装策略（历史命令，不必重跑）
```bash
python -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-cache-dir numpy==1.26.3 pandas==2.2.2 transformers==4.57.1 accelerate==1.10.1 datasets==4.2.0 fire==0.7.1 wandb==0.22.2 scipy==1.14.0
python -m pip install --no-cache-dir bitsandbytes==0.48.1
```
验证：pip check 无破损依赖；核心导入通过；sft.py --help 正常；data_test.py 14/14。Pydantic 警告及 Pandas SettingWithCopyWarning 未导致本次测试失败。真实训练依赖仍待验证。

## 实际清单
云端已执行 pip freeze 保存 study_outputs/day8/requirements_runpod.txt。此文件原文没有上传，不能根据原始 requirements.txt 伪造。下次开机可通过 JupyterLab 下载该文件；或在终端 cat 查看。Day10 更新版本清单另存于 study_outputs/day10/package_versions.txt。
