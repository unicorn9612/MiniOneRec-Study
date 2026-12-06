# 环境搭建方案

## 目标与实际配置
2026-12-03；项目 MiniOneRec；商品类别 Industrial_and_Scientific。目标是单卡流程验证，不是八卡完整复现。

| 项目 | 实际配置 |
|---|---|
| 平台 | RunPod，EU-RO-1 |
| GPU | RTX 4090 × 1，24GB |
| 基础镜像 | 官方 PyTorch 2.8.0 + CUDA 12.8，Ubuntu 24.04（所选模板） |
| 驱动 | 595.112.07，nvidia-smi 显示 CUDA 13.2 |
| 独立环境 | minionerec，Python 3.10.22 |
| PyTorch | 2.6.0+cu124，CUDA 12.4 |
| 存储 | 50GB 临时盘 + 50GB Network volume |
| Git commit | 0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1 |

原计划 Day10 为 Python 3.11，实际采用 3.10.22；核心导入通过，暂不重建。原计划优先 A100 80GB，实际为 24GB 单卡 Pilot。

## 目录规划
```text
/workspace/
  miniconda3/envs/minionerec/
  MiniOneRec/
    data/Amazon/
    study_outputs/day8/
    study_outputs/day9/
    study_outputs/day10/
  hf_cache/
  data/
  checkpoints/
  logs/
  sid_variants/
  experiment_results/
  storage_test.txt
```
项目、环境和实验结果保存在网络盘；容器临时盘停机后会清除。网络盘安装大量小文件较慢，这是持久化方案的代价，尚未实测具体瓶颈。

## 实际操作与恢复
```bash
source /workspace/miniconda3/etc/profile.d/conda.sh
conda activate minionerec
cd /workspace/MiniOneRec
cat /workspace/storage_test.txt
python --version
nvidia-smi
```
以上为下次重新挂载同一网络盘后的检查命令，当前尚未验证停机重启后的读取。启动时需确认显卡可用；不用 GPU 时停止 Pod，不删除网络盘。

## 验证结果
GPU 矩阵乘法成功；Git commit 一致；七个核心数据文件存在（尚未做逐文件哈希校验）；核心依赖导入成功；SFT help 启动成功；14 项 Dataset 单元测试通过（0.114s）。真实模型加载及训练未验证。七个文件为 train/valid/test CSV、info TXT、index JSON、item JSON、emb-qwen-td NPY。
