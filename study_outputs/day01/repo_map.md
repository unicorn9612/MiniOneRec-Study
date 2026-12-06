# MiniOneRec 仓库结构图

## 1. 数据准备 (Data Preparation)
- `data/amazon18_data_process.py` / `amazon23_data_process.py`: 原始 Amazon 评论数据的 K-core 过滤与划分。
- `data/Amazon/`: 存放处理后的 `train`/`valid`/`test` CSV 文件，以及 `index`/`info` JSON。
- `convert_dataset.py`: 将 RQ 训练的数据转换为 SFT/RL 需要的格式（注入 SID 等）。

## 2. 文本 Embedding 生成 (Text2Embedding)
- `rq/text2emb/amazon_text2emb.py`: 将商品 title + description 通过 Qwen 文本模型转换为向量并保存为 `.npy`。

## 3. SID 构建 (SID Construction)
- `rq/models/rqvae.py` & `rq/models/rq.py` & `rq/models/vq.py`: RQ-VAE 模型的主体结构。
- `rq/rqvae.py`: RQ-VAE 的训练入口（基于连续 Embedding 训练多级残差量化器）。
- `rq/generate_indices.py`: 训练好 RQ-VAE 后，生成 SID 索引文件（`.index.json`）。
- `rq/rqkmeans_constrained.py` 等: 备选的 SID 生成方案。
- `sid_generation/`: 更多 CPU 版本的 SID 生成方案（如 PRQ-KMeans, RQ-OPQ 等）。

## 4. SFT & RL (模型训练)
- `sft.py` / `sft.sh`: 监督微调入口。
- `rl.py` / `rl.sh`: 强化学习（GRPO）入口。
- `minionerec_trainer.py`: 针对生成式推荐的定制化 Trainer（主要处理 RL 阶段逻辑）。
- `LogitProcessor.py`: 约束解码逻辑（确保模型只生成合法的 SID Token）。

## 5. 评估与基线 (Evaluation & Baseline)
- `evaluate.py` / `evaluate.sh`: 离线评估入口，计算 HR@K, NDCG@K 等。
- `calc.py`: 计算指标细节。
- `sasrec.py` / `SASRecModules_ori.py`: 传统序列推荐模型 SASRec 的基线实现。

## 6. 数据管道 (Data Pipeline)
- `data.py`: 包含 SFT 和 RL 训练所需的 Dataset 类（如 `SidSFTDataset`）。
- `data_test.py`: 数据管道的单元测试。