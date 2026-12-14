# DAY14 Checkpoint 恢复记录

## 目标与方法
从原实验 checkpoint-95 恢复至计划总步数96，维持模型、数据、SID、冻结方式、种子和超参数不变。复制 run_sft_pilot.sh 为 run_sft_resume.sh，仅修改输出目录、日志目录和增加 resume_from_checkpoint。原始成果不覆盖。

## 结果
|指标|原始第96步|恢复第96步|
|---|---:|---:|
|Loss|5.9503|5.9503|
|Grad Norm|15.125|15.125|
|Learning Rate|3.947368421052631e-6|3.947368421052631e-6|

恢复耗时4.8297秒，日志显示96/96且只有一条新训练损失。三项指标在日志精度下完全一致，支持恢复成功，但未逐位验证全部优化器、随机状态或权重。源 checkpoint 有 optimizer.pt、scheduler.pt、rng_state.pth、trainer_state.json（终端记录）。恢复输出独立保存于 /workspace/checkpoints/day14_resume/final_checkpoint；因最佳模型回载，不应将该目录视为第96步原始权重的独立快照。

## 警告解释
- eval_steps/save_steps: 0.05 与5，比例换算 ceil(96×0.05)=5，含义一致。
- lm_head.weight: 共享权重解释得到原实验重载验证支持，但未单独检查恢复导出模型。
- 恢复汇总 train_loss=0.0619825373，约为5.9503/96，不能与完整训练平均损失6.5763直接比较。

证据：sft_resume.log、原始 sft_pilot.log、trainer_state.json、run_sft_resume.sh。
