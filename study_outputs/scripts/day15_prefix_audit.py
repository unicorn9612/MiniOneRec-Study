import pandas as pd
from transformers import AutoTokenizer
from data import EvalSidDataset
from evaluate import get_hash

MODEL_PATH = "/workspace/checkpoints/day13_pilot/final_checkpoint"

TEST_PATH = "data/Amazon/test/Industrial_and_Scientific_5_2016-10-2018-11.csv"

INFO_PATH = "data/Amazon/info/Industrial_and_Scientific_5_2016-10-2018-11.txt"

# 1. 加载训练后的 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Tokenizer vocab size:", len(tokenizer))
print("EOS token ID:", tokenizer.eos_token_id)

# 2. 检查 Response 起始标记
prefix_index = 3

response_ids = tokenizer("### Response:\n").input_ids

print("\n=== Response Prefix ===")
print("Response token IDs:", response_ids)
print("Response tokens:", tokenizer.convert_ids_to_tokens(response_ids))
print("Response token count:", len(response_ids))

# 3. 按 evaluate.py 的逻辑构造合法前缀字典
with open(INFO_PATH, "r") as f:
    semantic_ids = [
        line.split("\t")[0].strip()
        for line in f
    ]

hash_dict = {}
all_sequences = []

for sid in semantic_ids:
    ids = tokenizer(
        f"### Response:\n{sid}\n"
    ).input_ids

    ids.append(tokenizer.eos_token_id)
    all_sequences.append(ids)

    for i in range(prefix_index, len(ids)):
        if i == prefix_index:
            key = get_hash(ids[:i])
        else:
            key = get_hash(ids[prefix_index:i])

        hash_dict.setdefault(key, set()).add(ids[i])

print("\n=== Prefix Dictionary ===")
print("Catalog items:", len(semantic_ids))
print("Unique SIDs:", len(set(semantic_ids)))
print("Prefix dictionary size:", len(hash_dict))

# 4. 检查真实商品的完整生成路径
failed_paths = 0

for ids in all_sequences:
    for i in range(prefix_index, len(ids)):
        if i == prefix_index:
            key = get_hash(ids[:i])
        else:
            key = get_hash(ids[prefix_index:i])

        if ids[i] not in hash_dict.get(key, set()):
            failed_paths += 1
            break

print("Failed catalog paths:", failed_paths)

# 5. 检查真实测试样本的 Prompt
dataset = EvalSidDataset(
    train_file=TEST_PATH,
    tokenizer=tokenizer,
    max_len=2560,
    category="industrial and scientific items",
    test=True,
    sample=8,
    seed=42,
    K=0
)

matched = 0

print("\n=== Real Prompt Prefix Check ===")

for i in range(len(dataset)):
    sample = dataset[i]
    input_ids = sample["input_ids"]

    prompt_tail = input_ids[-prefix_index:]
    key = get_hash(prompt_tail)

    allowed = hash_dict.get(key, set())

    if allowed:
        matched += 1

    print(
        f"Sample {i + 1}: "
        f"prefix={prompt_tail}, "
        f"matched={bool(allowed)}, "
        f"allowed_tokens={len(allowed)}"
    )

print("\n=== Summary ===")
print(f"Matched prompts: {matched}/{len(dataset)}")
print("Failed catalog paths:", failed_paths)

passed = (
    len(response_ids) == prefix_index
    and matched == len(dataset)
    and failed_paths == 0
)

print("Prefix audit:", "PASS" if passed else "FAIL")