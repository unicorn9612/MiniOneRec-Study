import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics.pairwise import cosine_similarity

# 替换为你本地的实际路径（如果没有文件，见下方备用方案）
npy_path = r"D:\Projects\MiniOneRec\data\Amazon\index\Industrial_and_Scientific.emb-qwen-td.npy"

# 如果没有真实文件，生成一个模拟数据（N=3636 个商品，D=3584维）
if not os.path.exists(npy_path):
    print("未找到真实 .npy 文件，生成模拟数据进行流程演示...")
    # 假设 3636 个商品，3584 维（Qwen 的隐层维度）
    embeddings = np.random.randn(3636, 3584).astype(np.float32) 
else:
    print("加载真实 .npy 文件...")
    embeddings = np.load(npy_path)

print(f"1. 维度 (N, D): {embeddings.shape}")
print(f"2. 数据类型: {embeddings.dtype}")

# 3. NaN 和 Inf 检查
nan_count = np.isnan(embeddings).sum()
inf_count = np.isinf(embeddings).sum()
print(f"3. 异常值: NaN={nan_count}, Inf={inf_count}")

# 4. 向量范数 (L2 norm)
norms = np.linalg.norm(embeddings, axis=1)
print(f"4. 向量范数分布: 均值={norms.mean():.4f}, 最大={norms.max():.4f}, 最小={norms.min():.4f}")

# 5. 是否存在全零向量
zero_vectors = np.all(embeddings == 0, axis=1).sum()
print(f"5. 全零向量数量: {zero_vectors}")

# 6. 范数分布图
plt.figure(figsize=(8, 5))
plt.hist(norms, bins=50, color='coral', edgecolor='black')
plt.title('Embedding L2 Norm Distribution')
plt.xlabel('L2 Norm')
plt.ylabel('Frequency')
plt.savefig('embedding_norm_distribution.png')
print("已保存范数分布图到 embedding_norm_distribution.png")

# 7. 余弦相似度抽样检验
print("\n--- 抽取前 3 个商品计算余弦相似度 ---")
sim_matrix = cosine_similarity(embeddings[:3], embeddings[:5])
print("前 3 个商品之间的相似度矩阵 (3x5):")
print(sim_matrix)

# 假设 batch=1, seq_len=3, hidden_dim=2
last_hidden_state = np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
# 假设第三个词是 padding（没有意义的补位）
attention_mask = np.array([[1, 1, 0]])

# 错误做法：直接求平均
print("直接平均 (含 Padding):", last_hidden_state.mean(axis=1))

# 正确做法：Masked Mean Pooling
mask_expanded = np.expand_dims(attention_mask, -1)
sum_embeddings = np.sum(last_hidden_state * mask_expanded, axis=1)
sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
mean_output = sum_embeddings / sum_mask
print("Masked 平均 (去 Padding):", mean_output)