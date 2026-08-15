from pathlib import Path
import argparse
import collections
import json
import re

ENTRY_PATTERN = re.compile(
    r"^pair(?P<pair>\d+)/cam(?P<cam>[AB])/"
    r"cam[AB]_id_(?P<pid>\d+)_num_(?P<num>\d+)\.png$"
)


def parse_entry(line: str) -> dict:
    """解析一行官方文件记录。"""
    match = ENTRY_PATTERN.fullmatch(line.strip())
    if match is None:
        raise ValueError(f"无法解析的记录: {line!r}")

    # 正则表达式提取出的内容原本都是字符串，这里把数字转成整数。
    return {
        "path": line.strip(),
        "pair": int(match.group("pair")),
        "cam": match.group("cam"),
        "pid": int(match.group("pid")),
        "num": int(match.group("num")),
    }


def audit_split(data_root: Path, split: str) -> dict:
    """审计train或test列表。"""
    list_path = data_root / f"{split}_files.txt"
    lines = [
        line.strip()
        for line in list_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    records = []
    invalid_entries = []
    for line in lines:
        try:
            records.append(parse_entry(line))
        except ValueError:
            invalid_entries.append(line)

    missing_files = [
        record["path"]
        for record in records
        if not (data_root / record["path"]).is_file()
    ]
    pids = {record["pid"] for record in records}

    # Counter 会把相同来源的图片数自动累加。
    source_counts = collections.Counter(
        f"pair{record['pair']:02d}/cam{record['cam']}" for record in records
    )
    pair_counts = collections.Counter(
        f"pair{record['pair']:02d}" for record in records
    )

    return {
        "list_file": str(list_path),
        "image_count": len(records),
        "identity_count": len(pids),
        "identity_ids": sorted(pids),
        "pair_counts": dict(sorted(pair_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "invalid_entry_count": len(invalid_entries),
        "invalid_entries": invalid_entries,
        "missing_file_count": len(missing_files),
        "missing_files": missing_files,
        "duplicate_entry_count": len(lines) - len(set(lines)),
    }


def count_distractors(data_root: Path) -> int:
    """统计Distractors目录中的图像。"""
    distractor_root = data_root / "Distractors"
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    return sum(
        1
        for path in distractor_root.rglob("*")
        if path.is_file() and path.suffix.lower() in image_suffixes
    )


def main() -> None:
    """解析参数、汇总结果、打印并写入JSON。"""
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="审计 MoRe 数据集文件和划分")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=project_root / "MoRe" / "MoRe - Final Version",
        help="MoRe - Final Version 文件夹的位置",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "reports" / "t001_more_audit.json",
        help="JSON 审计报告的保存位置",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    train = audit_split(data_root, "train")
    test = audit_split(data_root, "test")
    overlap = sorted(set(train["identity_ids"]) & set(test["identity_ids"]))

    report = {
        "data_root": str(data_root),
        "train": train,
        "test": test,
        "train_test_identity_overlap_count": len(overlap),
        "train_test_identity_overlap_ids": overlap,
        "distractor_count": count_distractors(data_root),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"train: {train['image_count']} 张图片, {train['identity_count']} 个 identity")
    print(f"test:  {test['image_count']} 张图片, {test['identity_count']} 个 identity")
    print(f"train/test 重叠 identity: {len(overlap)}")
    print(f"缺失文件: {train['missing_file_count'] + test['missing_file_count']}")
    print(f"distractors: {report['distractor_count']}")
    print(f"报告已保存到: {args.output.resolve()}")


if __name__ == "__main__":
    main()
