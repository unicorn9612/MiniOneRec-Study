"""Check three Day 7 Dataset behaviors without training or loading an LLM."""

import argparse
import ast
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


CATEGORY = "Industrial_and_Scientific"
STEM = f"{CATEGORY}_5_2016-10-2018-11"
DAY6_COLLISION = "<a_223><b_80><c_0>"
RESPONSE = "### Response:\n"


class InspectTokenizer:
    """One deterministic token per character, so a prompt can be read back."""

    pad_token_id = 0
    bos_token_id = 2
    eos_token_id = 3

    def encode(self, text):
        return [ord(char) + 10 for char in text]

    def decode(self, ids):
        return "".join(chr(token - 10) for token in ids if token >= 10)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def find_repo():
    for candidate in (*Path(__file__).resolve().parents, Path.cwd()):
        if (candidate / "data.py").is_file() and (candidate / "data" / "Amazon").is_dir():
            return candidate
    raise ValueError("Cannot locate MiniOneRec. Save this script under the repo, or pass --repo-root.")


def find_train(folder):
    for extension in (".csv", ".txt"):
        path = folder / f"{STEM}{extension}"
        if path.is_file():
            return path
    matches = sorted(path for path in folder.glob(f"{CATEGORY}*")
                     if path.is_file() and path.suffix.lower() in {".csv", ".txt"})
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Cannot select a training file in {folder}. Pass --train-file.")


def copy_one_sample(source, destination):
    """Use a real row, normalizing only how the history list is serialized."""
    fields = ("history_item_sid", "item_sid")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        first = stream.readline()
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter="\t" if "\t" in first else ",")
        require(set(fields) <= set(reader.fieldnames or ()), "Missing SID fields in training CSV.")
        for row in reader:
            target = (row.get("item_sid") or "").strip()
            try:
                history = ast.literal_eval(row.get("history_item_sid") or "")
            except (SyntaxError, ValueError):
                continue
            if target and isinstance(history, list) and history and all(isinstance(sid, str) for sid in history):
                row["history_item_sid"] = repr(history)
                with destination.open("w", encoding="utf-8", newline="") as sample:
                    writer = csv.DictWriter(sample, fieldnames=fields, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerow(row)
                return reader.line_num, target, history
    raise ValueError("No usable row with a nonempty SID history was found.")


def check_eval(dataset_class, common, tokenizer, history):
    sample = dataset_class(**common, test=True)[0]
    ids = sample["input_ids"]
    require(set(sample) == {"input_ids", "attention_mask"}, "Unexpected fields in test mode.")
    require(sample["attention_mask"] == [1] * len(ids), "Unexpected attention mask.")
    prompt = tokenizer.decode(ids)
    require(prompt.endswith(RESPONSE), "Prompt does not finish at the empty response marker.")
    require(", ".join(history) in prompt, "Expected ordered history was not found in the prompt.")
    require(tokenizer.eos_token_id not in ids, "Unexpected EOS in the test prompt.")
    print(f"[PASS] EvalSidDataset(test=True): prompt={len(ids)} tokens, empty response, no labels.")
    print("       Prompt tail:", repr(prompt[prompt.rfind("### User Input:"):]))


def check_sft(dataset_class, common, tokenizer, target):
    sample = dataset_class(**common, test=False)[0]
    ids, labels = sample["input_ids"], sample["labels"]
    require(len(ids) == len(labels) == len(sample["attention_mask"]), "SFT fields have different lengths.")
    require(sample["attention_mask"] == [1] * len(ids), "Unexpected attention mask.")
    expected_answer = tokenizer.encode(target + "\n") + [tokenizer.eos_token_id]
    prompt_length = len(ids) - len(expected_answer)
    require(prompt_length > 0, "Prompt is empty.")
    require(tokenizer.decode(ids[:prompt_length]).endswith(RESPONSE), "Prompt boundary is incorrect.")
    require(ids[prompt_length:] == expected_answer, "Appended target does not match the CSV target and EOS.")
    require(labels[:prompt_length] == [-100] * prompt_length, "Prompt labels must all be -100.")
    require(labels[prompt_length:] == expected_answer, "Answer labels do not match the target tokens.")
    print(f"[PASS] SidSFTDataset: prompt={prompt_length} masked tokens; "
          f"answer={len(expected_answer)} supervised tokens, including EOS.")
    print("       labels at boundary:", labels[max(0, prompt_length - 4):prompt_length + 8])


def check_collision(dataset_class, item_path, index_path, tokenizer):
    with item_path.open(encoding="utf-8-sig") as stream:
        metadata = json.load(stream)
    with index_path.open(encoding="utf-8-sig") as stream:
        index = json.load(stream)

    members = [
        (item_id, metadata[item_id]["title"])
        for item_id, tokens in index.items()
        if tokens and "".join(tokens) == DAY6_COLLISION and item_id in metadata
    ]
    require(len({title for _, title in members}) >= 2,
            f"No multiple titles for the Day 6 SID {DAY6_COLLISION} in {index_path.name}. "
            "Use --index-file to point to the index used on Day 6.")
    # Building the mapping precedes sampling. Tokenize only one of the resulting rows.
    dataset = dataset_class(item_file=str(item_path), index_file=str(index_path),
                            tokenizer=tokenizer, sample=1, test=True)
    retained = dataset.sid2title.get(DAY6_COLLISION)
    require(retained == members[-1][1], "The stored title does not match the last title in index order.")
    print(f"[PASS] Confirmed overwrite in SidItemFeatDataset.sid2title for {DAY6_COLLISION}:")
    for item_id, title in members:
        print(f"       {item_id}: {title}")
    print(f"       Retained last title ({members[-1][0]}): {retained}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, help="MiniOneRec root containing data.py")
    parser.add_argument("--train-file", type=Path, help="Override the training CSV path")
    parser.add_argument("--item-file", type=Path, help="Override the item metadata JSON path")
    parser.add_argument("--index-file", type=Path, help="Override the Day 6 SID index JSON path")
    args = parser.parse_args()
    root = args.repo_root.resolve() if args.repo_root else find_repo()
    amazon = root / "data" / "Amazon"
    train_path = args.train_file.resolve() if args.train_file else find_train(amazon / "train")
    index_path = args.index_file or amazon / "index" / f"{CATEGORY}.index.json"
    item_path = args.item_file or amazon / "index" / f"{CATEGORY}.item.json"
    sys.path.insert(0, str(root))
    from data import EvalSidDataset, SidItemFeatDataset, SidSFTDataset

    tokenizer = InspectTokenizer()
    with TemporaryDirectory() as temporary:
        sample_file = Path(temporary) / "sample.csv"
        line, target, history = copy_one_sample(train_path, sample_file)
        print(f"Actual training row: {train_path.name}, CSV line {line}; target={target}")
        # Character tokenization makes the prompt longer than production tokenization.
        common = dict(train_file=str(sample_file), tokenizer=tokenizer,
                      max_len=100_000, category="industrial and scientific")
        checks = [
            ("Eval prompt", lambda: check_eval(EvalSidDataset, common, tokenizer, history)),
            ("SFT labels", lambda: check_sft(SidSFTDataset, common, tokenizer, target)),
            ("SID overwrite", lambda: check_collision(SidItemFeatDataset, item_path, index_path, tokenizer)),
        ]
        failures = 0
        for name, check in checks:
            try:
                check()
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"[FAIL] {name}: {error}", file=sys.stderr)
                failures += 1
    print(f"Result: {len(checks) - failures}/{len(checks)} checks passed.")
    return int(failures > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ImportError, ValueError) as error:
        sys.exit(f"Could not run checks: {error}")
