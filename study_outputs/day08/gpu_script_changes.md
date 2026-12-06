# 启动脚本单卡适配审计

以下仅为修改方案，未实际修改原始脚本，也未验证训练成功。

## SFT
| 参数 | 原始 | 单卡候选 |
|---|---|---|
| nproc_per_node | 8 | 1 |
| base_model | your_model_path | Day11 选择小型 Qwen2.5 Base |
| batch_size | 1024 | 16 |
| micro_batch_size | 16 | 1 |
| 理论累积步数 | 8 | 16 |
| num_epochs | help 默认10 | Pilot 1 |
| sample | help 默认-1 | 核对源码后限制样本 |
| output_dir | output_dir/xxx | /workspace/checkpoints/sft_pilot |
| freeze_LLM | False | 核对冻结实现后决定 |

有效批次 B=N×M×K，实际累积计算待核对 sft.py。train_from_scratch=False；SID/元数据路径保留。test_file 和 info_file 在原脚本只查找、打印，不作为对应参数传入。不能直接运行占位模型路径。

## RL
原脚本 accelerate launch --config_file ./config/zero2_opt.yaml --num_processes 8；train_batch_size=64、eval_batch_size=128、gradient_accumulation_steps=2、num_generations=16、beta=0.001、beam_search=True、sync_ref_model=True。单卡需重新核对批次定义、候选数量、参考模型、奖励实现与 DeepSpeed/TRL 兼容性。暂不执行。ZeRO-2 配置由 rl.sh 显式引用，sft.sh 未显式引用。

## Evaluation
| 参数 | 原始 | Smoke Test 候选 |
|---|---|---|
| cuda_list | 0,1,2,3,4,5,6,7 | 0 |
| cudalist | 0 1 2 3 4 5 6 7 | 0 |
| batch_size | 8 | 1 |
| num_beams | 50 | 10（仅流程测试） |
| max_new_tokens | 256 | 根据停止条件核对 |

流程：split.py → evaluate.py → merge.py → calc.py。两个设备列表必须同时修改。正式 HR@50/NDCG@50 必须有足够有效候选，不可用 10 beams 冒充相同评价规模。原脚本只要求至少一个结果 JSON 即继续合并，可能遗漏失败分片；正式实验应校验退出状态、样本数、重复及历史文件。

## 硬件适配
npu_support.py 在 torch_npu 导入成功后尝试重映射 CUDA 接口，否则捕获 ImportError；RTX 4090 不需要 NPU 库。IS_NPU 是导入状态而非完整硬件检测。
