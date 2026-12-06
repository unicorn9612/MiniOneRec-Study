# MiniOneRec 技术路线图

Amazon 商品与交互数据
        ↓
【数据预处理】 (data/amazon18_data_process.py) - K-core 过滤、时间划分
        ↓
商品 title + description
        ↓
【文本 Embedding】 (rq/text2emb/amazon_text2emb.py) - 使用 Qwen 提取语义向量 [N, D]
        ↓
【RQ-VAE 量化】 (rq/rqvae.py) - 训练多级残差量化器
        ↓
【生成 Semantic ID】 (rq/generate_indices.py) - 将每个商品转为多级离散 Token (如 [a, b, c])
        ↓
【数据格式转换】 (convert_dataset.py) - 构造用户历史序列 (SID 格式)
        ↓
【SFT 阶段】 (sft.py) - 基于用户历史预测下一个商品 SID，并辅以语言对齐任务
        ↓
【GRPO / RL 阶段】 (rl.py) - 基于组内相对优势的强化学习，对齐推荐目标
        ↓
【约束解码】 (LogitProcessor.py) - 限制生成范围，确保生成的 SID 合法、不重复
        ↓
【离线评估】 (evaluate.py) - 计算 HR@K / NDCG@K，以及与 SASRec 的对比