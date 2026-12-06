# DAY9 — 持久化存储与 Pod 迁移验证

- 验证日期：2026-12-06
- 平台：RunPod
- 原 Pod：`MiniOneRec-SFT`；迁移后：`MiniOneRec-SFT-migration`
- 项目：`/workspace/MiniOneRec`
- Git commit：`0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`

## 1. 验证背景

原 Pod 停止后，原 GPU 无法重新分配，控制台提示 GPU 不再可用。采用平台提供的自动迁移选项，新 Pod 启动成功，JupyterLab 可正常连接。未通过删除旧 Pod 或删除存储卷解决问题。

## 2. 验证方法与实际结果

| 检查 | 命令或依据 | 结果 |
|---|---|---|
| GPU 恢复 | `nvidia-smi` | RTX 4090，24564 MiB，驱动 595.112.07 |
| 网络存储挂载 | `df -h /workspace` | 网络文件系统挂载于 `/workspace` |
| 跨 Pod 文件保留 | `cat /workspace/storage_test.txt` | `MiniOneRec persistent storage test`，与原内容一致 |
| 源码版本 | `git rev-parse HEAD` | 与迁移前 commit 一致 |
| 工作树 | `git status --short` | 当时仅显示未跟踪的 `study_outputs/` |
| 环境目录 | `conda env list` | `/workspace/miniconda3/envs/minionerec` 可见并成功激活 |
| 数据文件 | `find` 检查 CSV、JSON、NPY | Industrial and Scientific 与 Office Products 文件均可定位 |
| 已有成果 | `find study_outputs -maxdepth 2 -type f` | DAY8 requirements、DAY9 GPU/commit、DAY10 测试及依赖日志保留 |

## 3. 可复现命令

```bash
nvidia-smi
df -h /workspace
cat /workspace/storage_test.txt
cd /workspace/MiniOneRec
git rev-parse HEAD
git status --short
source /workspace/miniconda3/etc/profile.d/conda.sh
conda env list
conda activate minionerec
```

## 4. 结论与边界

本次实际跨 Pod 迁移验证通过：项目、测试文件、Conda 环境及关键依赖得以恢复，后续 DAY11 和 DAY12 也已成功运行。原规划网络卷为 50 GB；`df -h` 显示的 2.3P 是底层共享文件系统容量，不能作为个人配额。未执行全部文件的迁移前后哈希比对，也未验证下一次重启后的新增模型缓存及 Tokenizer；不能据此宣称所有文件逐字节一致。容器临时目录不作为持久化存储依赖。

原始证据：`gpu_info.txt`、`git_commit.txt`、`migration_check.log`；DAY10 的 `gpu_compute_test.log`。
