import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from transformers import AutoTokenizer
from data import (
    SidSFTDataset,
    SidItemFeatDataset,
    FusionSeqRecDataset
)

tokenizer = AutoTokenizer.from_pretrained(
    "/workspace/checkpoints/day11_extended_tokenizer",
    local_files_only=True
)

train_file = (
    "data/Amazon/train/"
    "Industrial_and_Scientific_5_2016-10-2018-11.csv"
)

item_file = (
    "data/Amazon/index/"
    "Industrial_and_Scientific.item.json"
)

index_file = (
    "data/Amazon/index/"
    "Industrial_and_Scientific.index.json"
)

common = dict(
    tokenizer=tokenizer,
    max_len=512,
    sample=2,
    seed=42,
    category="industrial and scientific"
)

datasets = {
    "SidSFTDataset": SidSFTDataset(
        train_file=train_file,
        **common
    ),
    "SidItemFeatDataset": SidItemFeatDataset(
        item_file=item_file,
        index_file=index_file,
        **common
    ),
    "FusionSeqRecDataset": FusionSeqRecDataset(
        train_file=train_file,
        item_file=item_file,
        index_file=index_file,
        **common
    )
}

for name, dataset in datasets.items():

    print("\n" + "=" * 60)
    print("Dataset:", name)
    print("Sample count:", len(dataset))

    sample = dataset[0]

    ids = sample["input_ids"]
    labels = sample["labels"]
    mask = sample["attention_mask"]

    prompt_ids = [
        x for x, y in zip(ids, labels)
        if y == -100
    ]

    target_ids = [
        y for y in labels
        if y != -100
    ]

    print("\nPrompt:")
    print(tokenizer.decode(prompt_ids))

    print("\nTarget:")
    print(tokenizer.decode(target_ids))

    print("\ninput_ids:", ids)
    print("attention_mask:", mask)
    print("labels:", labels)

    print("\nSequence length:", len(ids))
    print("Masked tokens:", labels.count(-100))
    print("Supervised tokens:", len(target_ids))

    assert len(ids) == len(mask) == len(labels)
    assert len(target_ids) > 0
    assert all(x == 1 for x in mask)
    assert all(
        y == -100 or x == y
        for x, y in zip(ids, labels)
    )

    print("Basic sample validation: PASS")

print("\nDAY12 sample preview: PASS")