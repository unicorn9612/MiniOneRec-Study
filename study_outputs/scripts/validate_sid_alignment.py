"""Check MiniOneRec CSV item/SID alignment against the preset Amazon index."""

import argparse
import ast
from collections import Counter
import csv
from itertools import islice
import json
from pathlib import Path
import re
import sys


DATASET = "Industrial_and_Scientific"
STEM = f"{DATASET}_5_2016-10-2018-11"
SPLITS = ("train", "valid", "test")
FIELDS = ("history_item_id", "item_id", "history_item_sid", "item_sid")
TOKEN = re.compile(r"<([a-z])_[0-9]+>")


def project_root():
    return next((p for p in Path(__file__).resolve().parents
                 if (p / "data" / "Amazon").is_dir()), None)


def read_mapping(path):
    def object_from_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    with path.open(encoding="utf-8-sig") as stream:
        result = json.load(stream, object_pairs_hook=object_from_pairs)
    if not isinstance(result, dict) or not result:
        raise ValueError(f"{path}: expected a nonempty JSON mapping")
    return result


def split_path(data_dir, split, override):
    if override is not None:
        return override
    folder = data_dir / split
    for extension in (".csv", ".txt"):
        candidate = folder / (STEM + extension)
        if candidate.is_file():
            return candidate
    candidates = sorted(p for p in folder.glob(f"{DATASET}*")
                        if p.is_file() and p.suffix.lower() in {".csv", ".txt"})
    if len(candidates) == 1:
        return candidates[0]
    detail = ", ".join(p.name for p in candidates) or "none"
    raise ValueError(f"Cannot select {split} file in {folder} ({detail}). Specify --{split}.")


def parse_list(text):
    try:
        result = ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        raise ValueError("expected a serialized list") from exc
    if not isinstance(result, list):
        raise ValueError("expected a list")
    return result


def normalize_item_id(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    return str(value).strip() or None


def normalize_sid(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list) and value and all(isinstance(t, str) for t in value):
        if all(TOKEN.fullmatch(t.strip()) for t in value):
            return "".join(t.strip() for t in value)
    return ""


def sid_depth(sid):
    tokens = list(TOKEN.finditer(sid))
    if not tokens or "".join(token[0] for token in tokens) != sid:
        return None
    if any(token[1] != chr(ord("a") + i) for i, token in enumerate(tokens)):
        return None
    return len(tokens)


def audit_split(split, path, index, items, levels, limit, writer):
    issues = Counter()
    checked = passed = history_count = 0

    def issue(line, position, kind, item_id="", expected="", actual=""):
        issues[kind] += 1
        writer.writerow((split, path.name, line, position, kind, item_id, expected, actual))

    def check_item(line, position, raw_id, raw_sid):
        item_id = normalize_item_id(raw_id)
        actual = normalize_sid(raw_sid)
        if sid_depth(actual) != levels:
            issue(line, position, "csv_sid_format", item_id, f"{levels} ordered SID tokens", raw_sid)
        if item_id is None:
            issue(line, position, "invalid_item_id", actual=raw_id)
            return
        if item_id not in items:
            issue(line, position, "missing_metadata", item_id)
        if item_id not in index:
            issue(line, position, "missing_index", item_id)
            return
        expected = index[item_id]
        if sid_depth(expected) != levels:
            issue(line, position, "index_sid_format", item_id, f"{levels} ordered SID tokens", expected)
        if actual != expected:
            issue(line, position, "sid_mismatch", item_id, expected, raw_sid)

    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter="\t" if "\t" in header else ",")
        names = {name.split(":", 1)[0].strip(): name for name in (reader.fieldnames or [])}
        missing = set(FIELDS) - names.keys()
        if missing:
            raise ValueError(f"{path}: missing CSV columns: {', '.join(sorted(missing))}")

        for row in islice(reader, limit):
            checked += 1
            line = reader.line_num
            before = sum(issues.values())
            if None in row or any(row.get(names[field]) is None for field in FIELDS):
                issue(line, "row", "malformed_row")
                continue
            check_item(line, "target", row[names["item_id"]], row[names["item_sid"]])

            parsed = {}
            for field in ("history_item_id", "history_item_sid"):
                try:
                    parsed[field] = parse_list(row[names[field]])
                except ValueError:
                    issue(line, field, "invalid_history_list", actual=row[names[field]])
            if len(parsed) == 2:
                ids, sids = parsed["history_item_id"], parsed["history_item_sid"]
                if len(ids) != len(sids):
                    issue(line, "history", "history_length_mismatch", expected=len(ids), actual=len(sids))
                history_count += min(len(ids), len(sids))
                for position, (item_id, sid) in enumerate(zip(ids, sids), start=1):
                    check_item(line, f"history[{position}]", item_id, sid)
            passed += sum(issues.values()) == before

    if checked == 0:
        raise ValueError(f"{path}: no data rows")
    return checked, passed, history_count, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Override data/Amazon")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int, help="Check only the first N rows of each split")
    parser.add_argument("--levels", type=int, help="Override SID depth inferred from the index")
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=Path, help=f"Override the {split} CSV/TXT path")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.levels is not None and not 1 <= args.levels <= 26:
        parser.error("--levels must be between 1 and 26")

    root = project_root()
    if root is None and args.data_dir is None:
        parser.error("Place the script under MiniOneRec, or specify --data-dir.")
    data_dir = (args.data_dir or (root / "data" / "Amazon")).resolve()
    output = (args.output_dir or ((root or Path.cwd()) / "study_outputs" / "week01")).resolve()
    index_path = data_dir / "index" / f"{DATASET}.index.json"
    items_path = data_dir / "index" / f"{DATASET}.item.json"
    paths = {split: split_path(data_dir, split, getattr(args, split)) for split in SPLITS}

    index = {item_id: normalize_sid(sid) for item_id, sid in read_mapping(index_path).items()}
    items = read_mapping(items_path)
    depths = Counter(sid_depth(sid) for sid in index.values())
    if args.levels is None:
        if not depths or None in depths or len(depths) != 1:
            raise ValueError(f"Index has mixed or invalid SID depths: {dict(depths)}. "
                             "Confirm the intended format and pass --levels.")
        levels = next(iter(depths))
    else:
        levels = args.levels
    invalid_index_count = sum(count for depth, count in depths.items() if depth != levels)

    output.mkdir(parents=True, exist_ok=True)
    details_path = output / "sid_alignment_issues.csv"
    summary = []
    with details_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "file", "csv_line", "position", "issue", "item_id", "expected", "actual"))
        for split, path in paths.items():
            summary.append((split, path, *audit_split(split, path, index, items, levels, args.limit, writer)))

    scope = "全量" if args.limit is None else f"每个划分最多前 {args.limit} 行"
    lines = [
        "# Day 7｜SID 数据对齐验证", "",
        f"- 范围：{scope}。",
        f"- SID 映射：`{index_path.name}`，共 {len(index):,} 个 ID。",
        f"- 商品元数据：`{items_path.name}`，共 {len(items):,} 个 ID。",
        f"- 预期 SID 层数：{levels}，索引中格式或层数异常数：{invalid_index_count}。",
        "- 按历史位置及目标列对照商品 ID 和 SID，并检查元数据存在性。SID 格式核对层级顺序与编号写法。",
        "- 此检查不判断 SID 是否唯一，也不核实名义码本容量。", "",
        "| 划分 | 文件 | 检查行数 | 通过行数 | 异常行数 | 历史配对位置数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split, path, checked, passed, histories, issues in summary:
        lines.append(f"| {split} | `{path.name}` | {checked:,} | {passed:,} | {checked-passed:,} | {histories:,} |")
        print(f"{split:5} | checked={checked:,} | passed={passed:,} | failed={checked-passed:,}")
    lines.extend(["", "## 异常次数", "",
                  "一行可以有多项异常。明细中的历史位置从 1 开始，CSV 行号对应该记录的末行。", ""])
    for split, _, _, _, _, issues in summary:
        breakdown = "，".join(f"`{key}` {count}" for key, count in sorted(issues.items()))
        lines.append(f"- {split}：{breakdown or '没有异常'}。")
    lines.append("\n详见 `sid_alignment_issues.csv`。")
    report = output / "sid_alignment_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SID levels: {levels}; invalid index entries: {invalid_index_count}")
    print(f"Report: {report}\nIssues: {details_path}")
    return int(bool(invalid_index_count or any(checked != passed for _, _, checked, passed, _, _ in summary)))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, csv.Error) as error:
        sys.exit(f"Validation could not finish: {error}")
