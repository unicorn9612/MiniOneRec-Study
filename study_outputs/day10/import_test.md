# DAY10 核心依赖与 Smoke Test 记录

## 范围与来源
依据此前 RunPod 实践及 DAY10 课堂复盘整理，不是本次实时运行日志。GPU Pod 已停止；本次不重新连接。原始证据在 `/workspace/MiniOneRec/study_outputs/day10/`，保留 `package_versions.txt`、`data_test.log`、`pip_check.log`。具体输出、退出码与未记录版本需以原始日志为准。

## 环境
- RunPod MiniOneRec-SFT，RTX 4090 24GB，16 vCPU，61GB RAM，EU-RO-1。
- Python 3.10.22，Conda 环境 `minionerec`，PyTorch 2.6.0+cu124，Transformers 4.57.1，bitsandbytes 0.48.1。
- 项目 `/workspace/MiniOneRec`；commit `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`。

## 验证矩阵
| 对象 | 记录状态 | 验证边界 |
|---|---|---|
| PyTorch | 导入及 GPU 计算通过 | 非全部算子测试 |
| CUDA | 可用，实际矩阵乘法通过 | 非完整模型训练 |
| Transformers | 核心检查通过 | 未加载真实 Base 模型 |
| Accelerate | 核心检查通过 | 未验证分布式训练，版本待原始日志核对 |
| bitsandbytes | 缺失问题已解决 | 未验证量化训练 |
| pip check | 据此前记录通过 | 仅声明依赖 |
| sft.py --help | 通过 | 入口、实际执行的导入，非 train() 完整执行 |
| data_test.py | 14项通过，约0.114秒 | 模拟数据与初始化断言 |
| TRL / DeepSpeed / FAISS / k-means-constrained | 暂缓安装及验证 | 后续按任务检查 |
| TorchRec / FBGEMM | 暂缓 | CUDA 与 ABI 兼容性待核对 |

## 下次需要验证时的命令（建议，不是本次实测）
```bash
findmnt -T /workspace
df -h /workspace
cat /workspace/storage_test.txt
source /workspace/miniconda3/etc/profile.d/conda.sh
conda activate minionerec
cd /workspace/MiniOneRec
which python
python --version
git rev-parse HEAD
python -m pip check
python -c "import torch, transformers, accelerate, bitsandbytes; print(torch.__version__, transformers.__version__, accelerate.__version__, bitsandbytes.__version__)"
python -c "import torch; print(torch.cuda.is_available()); x=torch.randn(100,100,device='cuda'); print((x@x).sum().item())"
python sft.py --help
```
如确需重新运行数据测试，使用新日志文件名避免覆盖原证据：
```bash
set -o pipefail
python data_test.py 2>&1 | tee study_outputs/day10/data_test_recheck.log
```
## 结论
原计划的核心模块及数据测试基础验收通过；完整依赖清单并未全部安装。DAY9 重启持久化检查仍待补充。不得据此宣称真实 Tokenizer、模型加载、SFT 或 GRPO 已通过。
