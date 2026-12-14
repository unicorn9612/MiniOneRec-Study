import json
import hashlib
import numpy as np
from pathlib import Path

p = Path("/workspace/data/day19")

config = json.loads(
    (p / "data_config.json").read_text(encoding="utf-8")
)

full = np.load(
    "/workspace/MiniOneRec/data/Amazon/index/"
    "Industrial_and_Scientific.emb-qwen-td.npy"
)

train = np.load(p / "day19_train_subset.npy")
ids = np.load(p / "train_item_ids.npy")
unseen = np.load(p / "unseen_item_ids.npy")

# 数据形状与类型检查
assert full.shape == (3686, 2560)
assert train.shape == (2048, 2560)
assert train.dtype == np.float32
assert ids.shape == (2048,)
assert unseen.shape == (1638,)

# 商品集合检查
assert len(np.unique(ids)) == 2048
assert len(np.unique(unseen)) == 1638
assert np.isfinite(train).all()

# 商品ID与向量对齐检查
assert np.array_equal(
    train, full[ids].astype(np.float32)
)

assert len(np.intersect1d(ids, unseen)) == 0

assert np.array_equal(
    np.union1d(ids, unseen),
    np.arange(3686)
)

# 文件哈希检查
data_hash = hashlib.sha256(
    (p / "day19_train_subset.npy").read_bytes()
).hexdigest()

ids_hash = hashlib.sha256(
    (p / "train_item_ids.npy").read_bytes()
).hexdigest()

assert data_hash == config["pilot_sha256"]
assert ids_hash == config["train_item_ids_sha256"]

print("Full catalog shape:", full.shape)
print("Training data shape:", train.shape)
print("Training dtype:", train.dtype)
print("Training items:", len(ids))
print("Unseen items:", len(unseen))
print("Training data SHA256:", data_hash)
print("SHA256 verification: PASSED")
print("Item alignment: PASSED")
print("Train/unseen separation: PASSED")
print("GPU DATA VALIDATION PASSED")