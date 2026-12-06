# DAY10 环境问题与处理记录

依据此前实践复盘整理；未重新连接 RunPod，也未读取云端原始日志全文。下列假设故障仅用于复习，不列为实测问题。

| 编号 | 问题或差异 | 处理 | 当前状态 |
|---|---|---|---|
| E01 | 原计划 Python 3.11，实际 3.10.22 | 保留已验证隔离环境，记录差异 | 核心验证通过 |
| E02 | 原始 TorchRec/FBGEMM 使用 cu118，当前 torch cu124 | 暂缓扩展，按需核对版本、ABI、构建标签 | 尚未验证 |
| E03 | 一次安装全部依赖可能替换 torch | 分批安装核心包，逐层检查 | 当前核心环境通过 |
| E04 | bitsandbytes 缺失影响入口 | 针对性补装 0.48.1 | 入口问题已解决；量化未验证 |
| E05 | Anaconda 服务条款要求 | 处理软件源访问条件 | 已解决（DAY9） |
| E06 | 网络盘安装耗时较长 | 保留持久化环境以备复用 | 已安装，性能原因未实测 |
| E07 | TRL、DeepSpeed、FAISS、k-means-constrained、TorchRec、FBGEMM 未纳入当前核心环境 | 后续按任务依赖补充 | 暂缓，不标记通过 |
| E08 | Pod 停止后持久化尚未复验 | 下次启动检查 findmnt、storage_test.txt、Conda 和原日志 | 待验收 |

## 后续依赖策略
已有 SID、单卡 SFT 且不启用 DeepSpeed：优先保留现有核心环境。重新生成约束聚类 SID：补充 k-means-constrained，FAISS 视具体路径。GRPO：优先核对 TRL；DeepSpeed 根据配置选择。不得仅因为任务涉及 Embedding 就安装 TorchRec/FBGEMM。

## 教学排错场景（非实际故障）
- 新包要求降级 torch：先 `python -m pip install --dry-run 包名`，检查版本需求；必要时用独立环境测试。
- `nvcc: command not found`：检查构建日志、`which nvcc`、PATH、CUDA_HOME、Toolkit；PyTorch GPU 能运行不保证可编译 CUDA 扩展。
- `undefined symbol`：核对 ABI、动态库和扩展构建版本。
- `CUDA out of memory`：优先检查显存、micro batch、序列长度与训练配置，不盲目更换依赖。

## 原始证据与限制
- `/workspace/MiniOneRec/study_outputs/day8/requirements_runpod.txt`
- `/workspace/MiniOneRec/study_outputs/day9/gpu_info.txt`
- `/workspace/MiniOneRec/study_outputs/day9/git_commit.txt`
- `/workspace/MiniOneRec/study_outputs/day10/package_versions.txt`
- `/workspace/MiniOneRec/study_outputs/day10/data_test.log`
- `/workspace/MiniOneRec/study_outputs/day10/pip_check.log`

原始日志未在本次重建。完整包版本、真实驱动具体版本及模型加载能力以实际日志和后续实测为准。DAY10 核心验收通过，完整可选依赖和端到端训练仍待验证。
