"""MiniOneRec Day 6: audit a preset SID index against catalog and interaction IDs."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re


DATASET = "Industrial_and_Scientific"
INTERACTION = f"{DATASET}_5_2016-10-2018-11.txt"
TOKEN = re.compile(r"<([a-z])_([0-9]+)>")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Path to data/Amazon")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--items", type=Path)
    parser.add_argument("--interactions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--index-only", action="store_true")
    scope.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--base-levels", type=int, default=3)
    parser.add_argument("--strip-confirmed-suffix", action="store_true",
                        help="Use only for a confirmed suffix-deduplicated exporter")
    parser.add_argument("--codebook-sizes", type=int, nargs="+",
                        help="Confirmed per-layer capacities from the matching config/checkpoint")
    parser.add_argument("--code-start", type=int, choices=(0, 1),
                        help="Confirmed first valid integer code for each layer")
    return parser.parse_args()


def project_root():
    return next((p for p in Path(__file__).resolve().parents
                 if (p / "data" / "Amazon").is_dir()), Path.cwd())


def read_object(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream, object_pairs_hook=unique_object)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a nonempty object keyed by item ID")
    return data


def parse_sid(value):
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, list) and all(isinstance(token, str) for token in value):
        text = "".join(token.strip() for token in value)
    else:
        return None
    matches = list(TOKEN.finditer(text))
    if not matches or "".join(m[0] for m in matches) != text:
        return None
    if any(m[1] != chr(97 + i) for i, m in enumerate(matches)):
        return None
    return tuple(int(m[2]) for m in matches)


def history_ids(value):
    value = value.strip()
    if not value:
        return []
    if value.startswith("["):
        try:
            result = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError("invalid history_item_id list") from exc
        if not isinstance(result, list):
            raise ValueError("expected a list in history_item_id")
        return [str(item).strip() for item in result if item is not None and str(item).strip()]
    return [item for item in re.split(r"[\s,]+", value) if item]


def read_interactions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter="\t" if "\t" in header else ",")
        fields = {name.split(":", 1)[0].strip(): name for name in (reader.fieldnames or [])}
        if "item_id" not in fields or "history_item_id" not in fields:
            raise ValueError(f"{path}: expected item_id and history_item_id; found {list(fields)}")
        targets, history = set(), set()
        rows = 0
        for row in reader:
            if None in row or any(row.get(fields[key]) is None for key in ("item_id", "history_item_id")):
                raise ValueError(f"{path}:{reader.line_num}: malformed interaction row")
            target = row[fields["item_id"]].strip()
            if target:
                targets.add(target)
            history.update(history_ids(row[fields["history_item_id"]]))
            rows += 1
    if not rows:
        raise ValueError(f"{path}: no interaction records found")
    return rows, targets, history


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def as_tokens(code):
    return "".join(f"<{chr(97 + i)}_{token}>" for i, token in enumerate(code))


def title_for(items, item_id):
    entry = items.get(item_id, {})
    return entry.get("title", "") if isinstance(entry, dict) else str(entry or "")


def save_plots(output, frequencies, sizes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"Level {i + 1}" for i in range(len(frequencies))]
    counts = [len(freq) for freq in frequencies]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(labels, counts, color="#286b9b", label="Observed codes")
    if sizes:
        ax.scatter(labels, sizes, marker="_", s=400, color="#9b4828", label="Confirmed capacity")
        ax.legend()
    ax.bar_label(ax.containers[0], padding=3)
    ax.set_ylim(0, max([1, *counts, *(sizes or [])]) * 1.17)
    ax.set_ylabel("Number of codes")
    ax.set_title("Codebook usage by level" if sizes else "Observed codes by level (capacity unknown)")
    fig.savefig(output / "sid_codebook_usage.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(len(labels), 1, figsize=(7, 2.35 * len(labels)),
                             squeeze=False, layout="constrained")
    for label, freq, (ax,) in zip(labels, frequencies, axes):
        values = sorted(freq.values(), reverse=True)
        ax.plot(range(1, len(values) + 1), values, color="#286b9b", linewidth=1.6)
        ax.set_title(label)
        ax.set_ylabel("Items")
        ax.set_xlabel("Observed code rank")
        if values:
            ax.set_yscale("log")
    fig.savefig(output / "sid_frequency_distribution.png", dpi=180)
    plt.close(fig)


def run(args):
    root = project_root()
    data = args.data_dir or root / "data" / "Amazon"
    index_path = args.index or data / "index" / f"{DATASET}.index.json"
    item_path = args.items or data / "index" / f"{DATASET}.item.json"
    interaction_path = args.interactions or data / "train" / INTERACTION
    if not args.interactions and not interaction_path.is_file():
        csv_path = interaction_path.with_suffix(".csv")
        if csv_path.is_file():
            interaction_path = csv_path
    output = args.output_dir or root / "study_outputs" / "day6"
    levels = args.base_levels
    sizes = args.codebook_sizes
    if not 1 <= levels <= 26 or (args.strip_confirmed_suffix and levels == 26):
        raise ValueError("invalid --base-levels for the selected token format")
    if sizes and (len(sizes) != levels or min(sizes) <= 0 or args.code_start is None):
        raise ValueError("provide a positive capacity per level and confirmed --code-start")
    if args.code_start is not None and not sizes:
        raise ValueError("--code-start requires confirmed --codebook-sizes")

    index = read_object(index_path)
    items = {} if args.index_only else read_object(item_path)
    interactions = None if args.index_only or args.catalog_only else read_interactions(interaction_path)
    structural = {}
    for item_id, value in index.items():
        code = parse_sid(value)
        allowed_lengths = {levels, levels + 1} if args.strip_confirmed_suffix else {levels}
        if code is not None and len(code) in allowed_lengths:
            structural[item_id] = code
    valid = {
        item_id: code for item_id, code in structural.items()
        if not sizes or all(args.code_start <= c < args.code_start + size
                            for c, size in zip(code, sizes))
    }

    metric_rows = []
    group_rows = []
    freq_rows = []
    report = [
        "# Day 6｜预置 SID 质量分析",
        "",
        f"- SID 文件：`{index_path.name}`",
        f"- 商品目录：{item_path.name if items else '未读取'}",
        f"- 交互数据：{interaction_path.name if interactions else '未读取'}",
        f"- 码本编号校验：{'按提供的同版本码本范围核对' if sizes else '仅校验 Token 格式、顺序和长度，真实合法编号集合未核验'}",
        "- 以文件中完全一致的商品 ID 作关联，标题仅来自 item.json。",
    ]

    def metric(scope, name, value, denominator="", note=""):
        metric_rows.append((scope, name, value, denominator, note))

    def coverage(scope, ids, label):
        matched = ids & valid.keys()
        rate = len(matched) / len(ids) if ids else None
        metric(scope, "coverage", rate, len(ids), f"matched={len(matched)}")
        result = f"{len(matched)}/{len(ids)} = {rate:.4%}" if rate is not None else "无可用 ID"
        report.append(f"- {label}：{result}。")
        if ids and not (ids & index.keys()):
            report.append("  - 两个文件的 ID 无重叠，请先核对 ID 体系。")
        return matched

    report.extend(["", "## 1. 映射与覆盖率", "",
                   f"- index.json 共 {len(index):,} 行。通过结构检查 {len(structural):,} 行，纳入统计 {len(valid):,} 行。"])
    metric("index", "entries", len(index))
    metric("index", "structurally_valid", len(structural))
    metric("index", "format_invalid", len(index) - len(structural))
    metric("index", "range_invalid", len(structural) - len(valid) if sizes else None)
    metric("index", "included", len(valid))
    catalog_matches = set()
    if items:
        catalog_matches = coverage("catalog", set(items), "商品目录覆盖率")
        metric("catalog", "index_ids_missing_from_catalog", len(index.keys() - items.keys()))
    if interactions:
        rows, targets, history = interactions
        metric("interactions", "rows", rows)
        coverage("interaction_target", targets, "训练交互目标商品覆盖率")
        coverage("interaction_history", history, "训练交互历史商品覆盖率")
        coverage("interaction_union", targets | history, "训练交互出现商品覆盖率")
    if args.index_only:
        report.append("- 商品目录未参与本次运行，因此商品目录覆盖率及组内标题待核验。")
    if interactions is None:
        report.append("- 交互文件未参与本次运行，因此交互商品覆盖率待核验。")

    report.extend(["", "## 2. 完整 SID 碰撞", "",
                   "碰撞率以该口径下有有效 SID 的商品为分母，即 `1 − 唯一 SID 数 / 有 SID 商品数`。缺少 SID 的商品通过覆盖率单独体现。"])

    def collisions(scope, mapping, label):
        grouped = defaultdict(list)
        for item_id, code in mapping.items():
            grouped[code].append(item_id)
        repeated = sorted(((code, ids) for code, ids in grouped.items() if len(ids) > 1),
                          key=lambda pair: (-len(pair[1]), pair[0]))
        count, unique = len(mapping), len(grouped)
        rate = 1 - unique / count if count else None
        metric(scope, "unique_sids", unique, count)
        metric(scope, "collision_rate", rate, count)
        metric(scope, "collision_groups", len(repeated))
        metric(scope, "items_in_collision_groups", sum(len(ids) for _, ids in repeated), count)
        if count:
            report.append(f"- {label}：{count:,} 件中有 {unique:,} 个唯一 SID，"
                          f"碰撞率 **{rate:.4%}**，共 {len(repeated)} 个重复组。")
        else:
            report.append(f"- {label}：无可计算样本。")
        for rank, (code, ids) in enumerate(repeated, start=1):
            for item_id in ids:
                group_rows.append((scope, rank, as_tokens(code), len(ids), item_id, title_for(items, item_id)))
            if rank <= 5 and scope == "preset_full":
                members = [f"{item_id}（{title_for(items, item_id)}）" if title_for(items, item_id) else item_id
                           for item_id in ids]
                report.append(f"  - `{as_tokens(code)}`：{', '.join(members)}")

    collisions("preset_full", valid, "预置文件完整 SID")
    if items:
        collisions("catalog_full", {i: valid[i] for i in sorted(catalog_matches)}, "商品目录已覆盖子集")
    if args.strip_confirmed_suffix:
        collisions("base_path", {i: code[:levels] for i, code in valid.items()}, "去掉已确认去重后缀的基本编码")
    else:
        report.append("- 此处的碰撞率仅描述预置产物。生成时如做过分配调整，调整前的碰撞需要原始编码文件。")

    report.extend(["", "## 3. 分层编码分布", "",
                   "| 层 | 观察到的编码数 | 码本容量 | 使用率 | 最高频编码（次数） | 最低频编码（次数） | Top 5 占比 |",
                   "|---|---:|---:|---:|---|---|---:|"])
    frequencies = [Counter(code[i] for code in valid.values()) for i in range(levels)]
    for i, freq in enumerate(frequencies, start=1):
        ordered = sorted(freq.items(), key=lambda pair: (-pair[1], pair[0]))
        total = sum(freq.values())
        cap = sizes[i-1] if sizes else None
        utilization = len(freq) / cap if cap else None
        top5 = sum(count for _, count in ordered[:5]) / total if total else None
        least = min(ordered, key=lambda pair: (pair[1], pair[0])) if ordered else None
        scope = f"level_{i}"
        metric(scope, "observed_codes", len(freq))
        metric(scope, "codebook_capacity", cap)
        metric(scope, "utilization", utilization, cap or "")
        metric(scope, "top1_share", ordered[0][1] / total if total else None, total)
        metric(scope, "top5_share", top5, total)
        metric(scope, "singleton_codes", sum(count == 1 for count in freq.values()))
        pct = f"{utilization:.2%}" if utilization is not None else "待确认"
        top = f"{top5:.2%}" if top5 is not None else "—"
        high = f"{ordered[0][0]}（{ordered[0][1]}）" if ordered else "—"
        low = f"{least[0]}（{least[1]}）" if least else "—"
        report.append(f"| {i} | {len(freq)} | {cap or '未知'} | {pct} | {high} | {low} | {top} |")
        for code, count in ordered:
            freq_rows.append((i, code, count, count / total))
    if valid:
        peak_level = max(range(levels), key=lambda i: sum(n for _, n in frequencies[i].most_common(5)))
        report.extend(["", f"按 Top 5 编码占比比较，第 {peak_level + 1} 层最集中。是否属于异常集中，还需要同配置的对照基准。"])

    output.mkdir(parents=True, exist_ok=True)
    (output / "sid_quality_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_csv(output / "sid_quality_metrics.csv", ("scope", "metric", "value", "denominator", "note"), metric_rows)
    write_csv(output / "sid_collision_groups.csv", ("scope", "group", "sid", "size", "item_id", "title"), group_rows)
    write_csv(output / "sid_code_frequency.csv", ("level", "code", "count", "share"), freq_rows)
    save_plots(output, frequencies, sizes)
    print("\n".join(report))
    print(f"\n输出目录：{output}")


if __name__ == "__main__":
    try:
        run(arguments())
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(f"分析未完成：{error}") from error
