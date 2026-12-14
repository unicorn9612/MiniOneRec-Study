import json
import math
from collections import Counter

PRED_PATH = (
    "/workspace/experiment_results/day15_16/"
    "predictions_100.json"
)

INFO_PATH = (
    "data/Amazon/info/"
    "Industrial_and_Scientific_5_2016-10-2018-11.txt"
)

# 1. 读取商品库与预测结果
with open(INFO_PATH, "r") as f:
    catalog = {
        line.split("\t")[0].strip()
        for line in f
    }

with open(PRED_PATH, "r") as f:
    data = json.load(f)

topk_list = [1, 3, 5, 10]

hr = {k: 0 for k in topk_list}
ndcg = {k: 0.0 for k in topk_list}

total_candidates = 0
invalid_count = 0
duplicate_count = 0
valid_unique_counts = []
candidate_lengths = []

# 2. 遍历全部测试样本
for row in data:

    target = row["output"]

    if isinstance(target, list):
        target = target[0]

    target = target.strip(' \n"')

    predictions = [
        sid.strip(' \n"')
        for sid in row["predict"]
    ]

    total_candidates += len(predictions)
    candidate_lengths.append(len(predictions))

    # 检查全部候选，不提前 break
    invalid_count += sum(
        sid not in catalog
        for sid in predictions
    )

    duplicate_count += (
        len(predictions) - len(set(predictions))
    )

    valid_unique_counts.append(
        len(set(predictions) & catalog)
    )

    # 3. 寻找真实商品首次命中的排名
    if target in predictions:
        rank = predictions.index(target) + 1
    else:
        rank = float("inf")

    # 4. 计算推荐指标
    for k in topk_list:
        if rank <= k:
            hr[k] += 1
            ndcg[k] += 1 / math.log2(rank + 1)

# 5. 输出实验结果
n = len(data)

print("=== Evaluation Summary ===")
print("Test samples:", n)
print("Total candidates:", total_candidates)
print("Candidate lengths:", dict(Counter(candidate_lengths)))

print("\n=== Recommendation Metrics ===")

for k in topk_list:
    print(
        f"HR@{k}: {hr[k] / n:.6f} | "
        f"NDCG@{k}: {ndcg[k] / n:.6f} | "
        f"Hits: {hr[k]}"
    )

print("\n=== SID Validity ===")
print("Invalid SIDs:", invalid_count)
print(
    "Valid SID ratio:",
    f"{1 - invalid_count / total_candidates:.4%}"
)

print("\n=== Candidate Diversity ===")
print("Duplicate candidates:", duplicate_count)
print(
    "Duplicate ratio:",
    f"{duplicate_count / total_candidates:.4%}"
)

print(
    "Mean unique valid candidates:",
    sum(valid_unique_counts) / n
)