from tqdm import tqdm
import sys
import json
import ast
from pathlib import Path
from collections import Counter

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import ConcatDataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq
from datasets import Dataset as HFDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data import (
    SidSFTDataset,
    SidItemFeatDataset,
    FusionSeqRecDataset
)

OUT = Path("study_outputs/day12")
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = "data/Amazon/train/Industrial_and_Scientific_5_2016-10-2018-11.csv"
ITEM = "data/Amazon/index/Industrial_and_Scientific.item.json"
INDEX = "data/Amazon/index/Industrial_and_Scientific.index.json"

tokenizer = AutoTokenizer.from_pretrained(
    "/workspace/checkpoints/day11_extended_tokenizer",
    local_files_only=True
)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

common = dict(
    tokenizer=tokenizer,
    max_len=512,
    sample=-1,
    seed=42,
    category="industrial and scientific"
)

# 1. Build full datasets
ds1 = SidSFTDataset(
    train_file=TRAIN, **common
)

ds2 = SidItemFeatDataset(
    item_file=ITEM,
    index_file=INDEX,
    **common
)

ds3 = FusionSeqRecDataset(
    train_file=TRAIN,
    item_file=ITEM,
    index_file=INDEX,
    **common
)

datasets_map = {
    "SidSFTDataset": ds1,
    "SidItemFeatDataset": ds2,
    "FusionSeqRecDataset": ds3
}

logs = []
stats = {}

vocab_size = len(tokenizer)
def log(message):
    print(message, flush=True)
    logs.append(str(message))


# 2. Validate all samples
for name, ds in datasets_map.items():

    lengths = []
    supervised = []

    for i in tqdm(range(len(ds)), desc=f"Validating {name}"):
        s = ds[i]

        ids = s["input_ids"]
        mask = s["attention_mask"]
        labels = s["labels"]

        assert len(ids) == len(mask) == len(labels)
        assert 0 < len(ids) <= 512
        assert all(x == 1 for x in mask)
        assert all(0 <= x < vocab_size for x in ids)

        target = [y for y in labels if y != -100]
        assert target

        n_prompt = len(ids) - len(target)

        assert n_prompt > 0
        assert labels == [-100] * n_prompt + ids[n_prompt:]
        assert target[-1] == tokenizer.eos_token_id

        # Check targets against original records
        if name == "SidSFTDataset":
            expected = str(ds.data.iloc[i]["item_sid"])

        elif name == "SidItemFeatDataset":
            expected = ds.data[i]["output"]

        else:
            sid = ds.data.iloc[i]["item_sid"]
            expected = ds.sid2title.get(sid, sid)

        expected_ids = tokenizer.encode(
            expected + "\n",
            add_special_tokens=False
        ) + [tokenizer.eos_token_id]

        assert target == expected_ids, (name, i)

        lengths.append(len(ids))
        supervised.append(len(target))

    stats[name] = {
        "samples": len(ds),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "mean_length": sum(lengths) / len(lengths),
        "total_tokens": sum(lengths),
        "supervised_tokens": sum(supervised),
        "supervised_ratio": sum(supervised) / sum(lengths),
        "samples_at_length_limit": lengths.count(512)
    }

    log(f"\n{name}")
    log(json.dumps(stats[name], indent=2))
    log("Full dataset validation: PASS")


# 3. Count task directions and SID lengths
task_counts = Counter(
    row["task"] for row in ds2.data
)

with open(INDEX, encoding="utf-8") as f:
    sid_index = json.load(f)

sid_lengths = Counter(
    len(sid) for sid in sid_index.values()
)

log(f"\nAlignment tasks: {dict(task_counts)}")
log(f"SID length distribution: {dict(sid_lengths)}")


# 4. Save representative real prompts
examples = [
    ("Sequential recommendation", ds1, 0),
    (
        "SID to Title",
        ds2,
        next(i for i, x in enumerate(ds2.data)
             if x["task"] == "sid2title")
    ),
    (
        "Title to SID",
        ds2,
        next(i for i, x in enumerate(ds2.data)
             if x["task"] == "title2sid")
    ),
    ("Fusion recommendation", ds3, 0)
]

report = ["# DAY12 Real Prompt Examples\n"]
batch_samples = []
batch_names = []

for name, ds, idx in examples:

    s = ds[idx]
    ids = s["input_ids"]
    labels = s["labels"]

    prompt_ids = [
        x for x, y in zip(ids, labels)
        if y == -100
    ]

    target_ids = [
        y for y in labels if y != -100
    ]

    report.append(f"\n## {name}\n")

    if ds is ds1 or ds is ds3:
        row = ds.data.iloc[idx]
        report.append(
            f"- Original history SID: {row['history_item_sid']}"
        )
        report.append(
            f"- Original target SID: {row['item_sid']}"
        )
    else:
        report.append(
            f"- Original record: {ds.data[idx]}"
        )

    report.extend([
        "\n### Prompt\n",
        "```text",
        tokenizer.decode(prompt_ids),
        "```",
        "\n### Target\n",
        "```text",
        tokenizer.decode(target_ids),
        "```",
        f"\n- Sequence length: {len(ids)}",
        f"- Supervised tokens: {len(target_ids)}",
        f"- input_ids: {ids}",
        f"- attention_mask: {s['attention_mask']}",
        f"- labels: {labels}"
    ])

    batch_samples.append(s)
    batch_names.append(name)

(OUT / "prompt_examples.md").write_text(
    "\n".join(report), encoding="utf-8"
)


# 5. Merge and convert datasets
merged = ConcatDataset([ds1, ds2, ds3])

hf_dataset = HFDataset.from_dict({
    k: [s[k] for s in merged]
    for k in merged[0].keys()
}).shuffle(seed=42)

assert len(merged) == len(hf_dataset)
assert len(merged) == sum(
    len(ds) for ds in datasets_map.values()
)

log(f"\nTotal training samples: {len(merged)}")
log(f"HF Dataset columns: {hf_dataset.column_names}")


# 6. Dynamic padding and batch verification
collator = DataCollatorForSeq2Seq(
    tokenizer,
    padding=True,
    pad_to_multiple_of=8,
    return_tensors="pt"
)

batch = collator(batch_samples)

ids = batch["input_ids"]
mask = batch["attention_mask"]
labels = batch["labels"]

assert ids.shape == mask.shape == labels.shape
assert ids.shape[1] % 8 == 0
assert torch.all(labels[mask == 0] == -100)
assert torch.all(
    ids[mask == 0] == tokenizer.pad_token_id
)

for i, original in enumerate(batch_samples):

    valid = mask[i] == 1

    assert ids[i][valid].tolist() == original["input_ids"]
    assert labels[i][valid].tolist() == original["labels"]

    padding = ids.shape[1] - len(original["input_ids"])

    assert mask[i].tolist() == (
        [0] * padding +
        [1] * len(original["input_ids"])
    )

log("\nBatch validation")

for k, v in batch.items():
    log(f"{k}: {tuple(v.shape)}, {v.dtype}")

log(f"Padding tokens: {(mask == 0).sum().item()}")
log(f"Supervised tokens: {(labels != -100).sum().item()}")
log("Dynamic padding validation: PASS")


# 7. Plot real label masking
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

regions = torch.where(
    mask == 0,
    0,
    torch.where(labels == -100, 1, 2)
).numpy()

fig, ax = plt.subplots(figsize=(13, 4))

ax.imshow(
    regions,
    aspect="auto",
    interpolation="nearest",
    cmap=ListedColormap([
        "#B0B0B0",
        "#7294C4",
        "#419A79"
    ]),
    vmin=0,
    vmax=2
)

ax.set_yticks(range(len(batch_names)))
ax.set_yticklabels(batch_names)
ax.set_xlabel("Token position")
ax.set_title("Real SFT Batch: Label Masking")

ax.legend(
    handles=[
        Patch(color="#B0B0B0", label="Padding"),
        Patch(color="#7294C4", label="Prompt (-100)"),
        Patch(color="#419A79", label="Target")
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=3
)

fig.tight_layout()

fig.savefig(
    OUT / "label_masking_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# 8. Save pipeline report
pipeline = [
    "# DAY12 Dataset Pipeline",
    "",
    "- Dataset: Industrial and Scientific",
    "- Tokenizer: Qwen2.5-0.5B with SID extension",
    "- Vocabulary size: " + str(len(tokenizer)),
    "- Maximum sample length: 512",
    "- Sampling: full dataset",
    "",
    "CSV + item.json + index.json",
    "-> Three datasets",
    "-> ConcatDataset",
    "-> Hugging Face Dataset",
    "-> Shuffle (seed=42)",
    "-> Data Collator",
    "-> Model-ready batch",
    "",
    "## Dataset statistics",
    "",
    "| Dataset | Samples | Mean length | Supervised ratio |",
    "|---|---:|---:|---:|"
]

for name, s in stats.items():
    pipeline.append(
        f"| {name} | {s['samples']} | "
        f"{s['mean_length']:.2f} | "
        f"{s['supervised_ratio']:.2%} |"
    )

pipeline.extend([
    "",
    f"- Total samples: {len(merged)}",
    f"- Alignment tasks: {dict(task_counts)}",
    f"- SID length distribution: {dict(sid_lengths)}",
    f"- Batch shape: {tuple(ids.shape)}",
    "- Full dataset structural and target checks: PASS",
    "- Dynamic left padding: PASS",
    "- Label masking: PASS",
    "- Model training: Not performed"
])

(OUT / "dataset_pipeline.md").write_text(
    "\n".join(pipeline), encoding="utf-8"
)

log("\nDAY12 full validation: PASS")

(OUT / "dataset_shape_log.txt").write_text(
    "\n".join(logs), encoding="utf-8"
)

print("All DAY12 reports saved.")