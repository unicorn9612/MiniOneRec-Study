# DAY9 — 云端环境搭建与恢复日志

## 1. 配置记录

| 项目 | 实际配置 |
|---|---|
| 平台 | RunPod |
| 初始 GPU | RTX 4090 24 GB |
| 初始资源规划 | 16 vCPU、61 GB RAM、50 GB 临时盘、50 GB 网络卷 |
| 持久化路径 | `/workspace` |
| Conda 环境 | `minionerec` |
| Python | 3.10.22 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.57.1 |
| Accelerate | 1.10.1 |
| 项目 commit | `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1` |

初始资源规划不等于迁移后 CPU、RAM 与个人存储配额的重新测量结果。

## 2. 实际过程

- 2026-12-03：创建 RunPod 实例，配置 Conda 环境，保存 GPU 信息及 Git commit；创建持久化目录并写入测试文件。
- 2026-12-03 至 04：完成核心依赖检查与 14 项 Dataset 单元测试，保存 pip freeze 和 pip check 结果。
- 2026-12-06：原 GPU 不可用，通过控制台自动迁移；JupyterLab 正常连接，`/workspace` 文件与原 Conda 环境恢复，未重建环境。
- 2026-12-06：确认 GPU 可识别、支持 BF16，并成功执行 CUDA 矩阵乘法；关键模型接口导入通过。
- 同日：关闭缺失依赖导致的 HF 高速下载选项，成功加载 Qwen2.5-0.5B；完成 SID 词表扩展和全量数据管道检查。为绘图补装 matplotlib 3.10.9，重新记录依赖清单。

## 3. 环境恢复命令

```bash
cd /workspace/MiniOneRec
source /workspace/miniconda3/etc/profile.d/conda.sh
conda activate minionerec
export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
python --version
python -m pip check
```

原始环境安装命令的完整历史未保留在当前记录中，以上是已使用的恢复方法，不是从零安装教程。完整软件版本以 `../day10/package_versions.txt` 为准。

## 4. 验收

迁移后 GPU、环境、项目 commit、测试文件和数据路径检查通过。实际 BF16 模型加载通过；未执行 SFT 反向传播、优化器更新或训练 Checkpoint 恢复。详细问题记录见 `../day10/environment_issues.md`。
