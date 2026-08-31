"""Build and verify the frozen MORE-A2B-PERPAIR-v2 protocol.

The development identities come only from the official training split. The
base seed is 42; pair ``p`` uses ``42 + p`` so every pair has an independent,
fully recorded deterministic draw. Images are never copied or moved.

Usage (from the project root, inside the ``reid_fbh`` environment):

    python tools/build_more_protocol_v2.py
    python tools/build_more_protocol_v2.py --check
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path


PROTOCOL_NAME = "MORE-A2B-PERPAIR-v2"
SEED = 42
DEV_FRACTION = 0.2
EXPECTED_PAIRS = tuple(range(1, 7))
MANIFEST_NAMES = (
    "train.txt",
    "dev_query.txt",
    "dev_gallery.txt",
    "official_query.txt",
    "official_gallery.txt",
)
ENTRY_PATTERN = re.compile(
    r"^pair(?P<pair>\d+)/cam(?P<cam>[AB])/"
    r"cam(?P<filename_cam>[AB])_id_(?P<pid>\d+)_num_(?P<num>\d+)\.png$"
)


def parse_entry(line: str) -> dict:
    """Parse one official split line and reject inconsistent camera labels."""
    path = line.strip()
    match = ENTRY_PATTERN.fullmatch(path)
    if match is None:
        raise ValueError(f"unparseable entry: {line!r}")
    if match.group("cam") != match.group("filename_cam"):
        raise ValueError(f"camera directory/filename mismatch: {path!r}")
    return {
        "path": path,
        "pair": int(match.group("pair")),
        "cam": match.group("cam"),
        "pid": int(match.group("pid")),
        "num": int(match.group("num")),
    }


def read_split(data_root: Path, split: str) -> list[dict]:
    """Read and validate every non-empty entry of an official split file."""
    split_path = data_root / f"{split}_files.txt"
    if not split_path.is_file():
        raise ValueError(f"official split file missing: {split_path}")
    lines = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    duplicates = sorted(
        path for path, count in collections.Counter(lines).items() if count > 1
    )
    if duplicates:
        raise ValueError(
            f"{split_path.name} contains {len(duplicates)} duplicate paths"
        )
    records = [parse_entry(line) for line in lines]
    actual_pairs = {record["pair"] for record in records}
    expected_pairs = set(EXPECTED_PAIRS)
    if actual_pairs != expected_pairs:
        raise ValueError(
            f"{split_path.name} pair coverage {sorted(actual_pairs)} != "
            f"expected {sorted(expected_pairs)}"
        )
    return records


def manifest_text(image_paths: list[str]) -> str:
    """Return stable manifest content: one sorted relative path per line."""
    return "\n".join(sorted(image_paths)) + "\n"


def write_manifest(path: Path, content: str) -> None:
    """Write one already validated manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def n_dev_for(n_ids: int) -> int:
    """Frozen dev-count rule: floor(0.2 * n + 0.5)."""
    return int(DEV_FRACTION * n_ids + 0.5)


def manifest_digest(manifest_texts: dict[str, str]) -> str:
    """Hash names, lengths, and bytes so manifest boundaries are unambiguous."""
    digest = hashlib.sha256()
    for relative_name in sorted(manifest_texts):
        content = manifest_texts[relative_name].encode("utf-8")
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(content)).encode("ascii"))
        digest.update(b"\0")
        digest.update(content)
    return digest.hexdigest()


def _construct_protocol(data_root: Path) -> tuple[dict, dict[str, str]]:
    """Construct and validate the report and expected manifests in memory."""
    train_records = read_split(data_root, "train")
    test_records = read_split(data_root, "test")

    train_pids = {record["pid"] for record in train_records}
    test_pids = {record["pid"] for record in test_records}
    train_test_overlap = sorted(train_pids & test_pids)
    if train_test_overlap:
        raise ValueError(
            f"train/test identity overlap: {len(train_test_overlap)} shared PIDs"
        )

    pair_dev_pids: dict[int, list[int]] = {}
    for pair in EXPECTED_PAIRS:
        pair_pids = sorted({r["pid"] for r in train_records if r["pair"] == pair})
        pair_seed = SEED + pair
        rng = random.Random(pair_seed)
        pair_dev_pids[pair] = sorted(
            rng.sample(pair_pids, n_dev_for(len(pair_pids)))
        )

    all_dev_pids = [pid for pids in pair_dev_pids.values() for pid in pids]
    duplicate_dev = sorted(
        pid for pid, count in collections.Counter(all_dev_pids).items() if count > 1
    )
    if duplicate_dev:
        raise ValueError(f"PIDs selected as dev in multiple pairs: {duplicate_dev}")

    protocol_root_relative = f"protocols/more/{PROTOCOL_NAME}"
    pair_reports: dict[str, dict] = {}
    totals = collections.Counter()
    manifest_texts: dict[str, str] = {}
    all_manifest_paths: list[str] = []
    all_train_pids: set[int] = set()
    all_dev_pid_set: set[int] = set()
    queries_without_positive = {"dev": 0, "official_test": 0}

    for pair in EXPECTED_PAIRS:
        pair_name = f"pair{pair:02d}"
        train_pair = [r for r in train_records if r["pair"] == pair]
        test_pair = [r for r in test_records if r["pair"] == pair]
        dev_pid_set = set(pair_dev_pids[pair])
        train_id_records = [r for r in train_pair if r["pid"] not in dev_pid_set]
        dev_records = [r for r in train_pair if r["pid"] in dev_pid_set]

        dev_query_records = [r for r in dev_records if r["cam"] == "A"]
        dev_gallery_records = [r for r in dev_records if r["cam"] == "B"]
        official_query_records = [r for r in test_pair if r["cam"] == "A"]
        official_gallery_records = [r for r in test_pair if r["cam"] == "B"]

        pair_train_pids = {r["pid"] for r in train_id_records}
        dev_pids_a = {r["pid"] for r in dev_query_records}
        dev_pids_b = {r["pid"] for r in dev_gallery_records}
        official_pids_a = {r["pid"] for r in official_query_records}
        official_pids_b = {r["pid"] for r in official_gallery_records}
        train_dev_overlap = sorted(pair_train_pids & dev_pid_set)
        dev_missing_matches = sorted(dev_pids_a ^ dev_pids_b)
        dev_query_without_positive = sorted(dev_pids_a - dev_pids_b)
        official_query_without_positive = sorted(official_pids_a - official_pids_b)

        if train_dev_overlap:
            raise ValueError(f"{pair_name} train/dev identity overlap: {train_dev_overlap}")
        if dev_missing_matches:
            raise ValueError(
                f"{pair_name} dev identities missing one camera: {dev_missing_matches}"
            )
        if dev_query_without_positive:
            raise ValueError(
                f"{pair_name} dev query PIDs without gallery positive: "
                f"{dev_query_without_positive}"
            )
        if official_query_without_positive:
            raise ValueError(
                f"{pair_name} official query PIDs without gallery positive: "
                f"{official_query_without_positive}"
            )

        contents = {
            "train.txt": [r["path"] for r in train_id_records],
            "dev_query.txt": [r["path"] for r in dev_query_records],
            "dev_gallery.txt": [r["path"] for r in dev_gallery_records],
            "official_query.txt": [r["path"] for r in official_query_records],
            "official_gallery.txt": [r["path"] for r in official_gallery_records],
        }
        for name, paths in contents.items():
            duplicates = len(paths) - len(set(paths))
            if duplicates:
                raise ValueError(f"{pair_name}/{name} has {duplicates} duplicate paths")
            manifest_texts[f"{pair_name}/{name}"] = manifest_text(paths)
            all_manifest_paths.extend(paths)

        counts = {
            "train_ids": len(pair_train_pids),
            "dev_ids": len(dev_pid_set),
            "official_test_ids": len({r["pid"] for r in test_pair}),
            "train_images": len(train_id_records),
            "dev_images": len(dev_records),
            "dev_query_images": len(dev_query_records),
            "dev_gallery_images": len(dev_gallery_records),
            "official_test_images": len(test_pair),
            "official_query_images": len(official_query_records),
            "official_gallery_images": len(official_gallery_records),
        }
        pair_reports[pair_name] = {
            "selection_seed": SEED + pair,
            "train_ids": counts["train_ids"],
            "dev_ids": counts["dev_ids"],
            "official_test_ids": counts["official_test_ids"],
            "dev_identity_ids": pair_dev_pids[pair],
            "train_images": counts["train_images"],
            "dev_images": counts["dev_images"],
            "dev_query_images": counts["dev_query_images"],
            "dev_gallery_images": counts["dev_gallery_images"],
            "official_test_images": counts["official_test_images"],
            "official_query_images": counts["official_query_images"],
            "official_gallery_images": counts["official_gallery_images"],
            "dev_identities_in_both_cameras": True,
            "dev_identities_missing_one_camera": [],
            "dev_query_pids_without_gallery_positive": [],
            "official_query_pids_without_gallery_positive": [],
            "train_dev_pid_intersection": train_dev_overlap,
            "manifests": {
                name.removesuffix(".txt"): (
                    f"{protocol_root_relative}/{pair_name}/{name}"
                )
                for name in MANIFEST_NAMES
            },
        }
        totals.update(counts)
        all_train_pids.update(pair_train_pids)
        all_dev_pid_set.update(dev_pid_set)
        queries_without_positive["dev"] += len(dev_query_without_positive)
        queries_without_positive["official_test"] += len(
            official_query_without_positive
        )

    duplicate_manifest_paths = len(all_manifest_paths) - len(set(all_manifest_paths))
    if duplicate_manifest_paths:
        raise ValueError(
            f"all manifests contain {duplicate_manifest_paths} duplicate paths"
        )
    missing_paths = sorted(
        {path for path in all_manifest_paths if not (data_root / path).is_file()}
    )
    if missing_paths:
        raise ValueError(f"{len(missing_paths)} manifest source images are missing")

    train_dev_overlap = sorted(all_train_pids & all_dev_pid_set)
    dev_test_overlap = sorted(all_dev_pid_set & test_pids)
    if train_dev_overlap or dev_test_overlap:
        raise ValueError(
            "global identity exclusivity failed: "
            f"train/dev={train_dev_overlap}, dev/test={dev_test_overlap}"
        )

    report = {
        "schema_version": 2,
        "protocol_name": PROTOCOL_NAME,
        "seed": SEED,
        "seed_details": {
            "base_seed": SEED,
            "strategy": "pair_seed = base_seed + pair_index",
            "pair_seeds": {
                f"pair{pair:02d}": SEED + pair for pair in EXPECTED_PAIRS
            },
        },
        "dev_fraction_rule": "n_dev = floor(0.2 * n_ids + 0.5)",
        "source_files": {
            "train_split": "train_files.txt",
            "test_split": "test_files.txt",
        },
        "implementation_choices": {
            "direction": "camA_query_to_camB_gallery",
            "evaluation_scope": "within_each_pair",
            "distractors_in_main_protocol": False,
            "dev_source": "official train identities only",
            "aggregation": "report per-pair, query-weighted, and macro",
        },
        "totals": dict(totals),
        "exclusivity": {
            "train_dev_pid_intersection": train_dev_overlap,
            "dev_official_test_pid_intersection": dev_test_overlap,
            "train_official_test_pid_intersection": train_test_overlap,
        },
        "pairs": pair_reports,
        "validation": {
            "missing_source_images": missing_paths,
            "missing_source_image_count": len(missing_paths),
            "duplicate_manifest_paths": duplicate_manifest_paths,
            "dev_queries_without_gallery_positive": queries_without_positive["dev"],
            "official_queries_without_gallery_positive": queries_without_positive[
                "official_test"
            ],
            "manifest_file_count": len(manifest_texts),
            "manifest_sha256_named": manifest_digest(manifest_texts),
        },
        "known_ambiguities": [
            "The paper does not state which camera side is probe.",
            "The paper does not state how six pair metrics are aggregated.",
            "The dataset package ships no official evaluation code.",
        ],
    }
    return report, manifest_texts


def build_protocol(data_root: Path, protocol_root: Path | None = None) -> dict:
    """Build a fully validated protocol and optionally write its manifests."""
    report, manifest_texts = _construct_protocol(data_root)
    if protocol_root is not None:
        for relative_name, content in manifest_texts.items():
            write_manifest(protocol_root / relative_name, content)
    return report


def check_protocol(data_root: Path, protocol_root: Path, report_path: Path) -> dict:
    """Verify reports and every on-disk manifest against reconstruction."""
    live_report, expected_manifests = _construct_protocol(data_root)
    if not report_path.is_file():
        raise ValueError(f"protocol report missing: {report_path}")
    report_text = report_path.read_text(encoding="utf-8")
    disk_report = json.loads(report_text)

    metadata_path = protocol_root.parent / f"{PROTOCOL_NAME}.json"
    if not metadata_path.is_file():
        raise ValueError(f"protocol metadata missing: {metadata_path}")
    metadata_text = metadata_path.read_text(encoding="utf-8")
    if metadata_text != report_text:
        raise ValueError("metadata and report bytes disagree; rebuild both together")
    if disk_report != live_report:
        raise ValueError("protocol report differs from deterministic reconstruction")

    actual_manifests: dict[str, str] = {}
    for relative_name, expected_text in expected_manifests.items():
        path = protocol_root / relative_name
        if not path.is_file():
            raise ValueError(f"manifest missing: {path}")
        actual_text = path.read_text(encoding="utf-8")
        if actual_text != expected_text:
            raise ValueError(f"manifest content drift: {relative_name}")
        actual_manifests[relative_name] = actual_text

    expected_names = set(expected_manifests)
    actual_names = {
        path.relative_to(protocol_root).as_posix()
        for path in protocol_root.rglob("*.txt")
    }
    if actual_names != expected_names:
        raise ValueError(
            "manifest file set drift: "
            f"missing={sorted(expected_names - actual_names)}, "
            f"unexpected={sorted(actual_names - expected_names)}"
        )

    actual_digest = manifest_digest(actual_manifests)
    recorded_digest = disk_report["validation"]["manifest_sha256_named"]
    if actual_digest != recorded_digest:
        raise ValueError(
            f"manifest digest drift: disk {actual_digest} != recorded {recorded_digest}"
        )
    return live_report


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    default_protocol_root = project_root / "protocols" / "more" / PROTOCOL_NAME
    parser = argparse.ArgumentParser(
        description=f"Build the {PROTOCOL_NAME} manifests and audit report"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=project_root / "MoRe" / "MoRe - Final Version",
    )
    parser.add_argument("--protocol-root", type=Path, default=default_protocol_root)
    parser.add_argument(
        "--report",
        type=Path,
        default=project_root / "reports" / "t006_more_protocol.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify reports and all 30 manifests against reconstruction",
    )
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    protocol_root = args.protocol_root.resolve()
    report_path = args.report.resolve()

    if args.check:
        report = check_protocol(data_root, protocol_root, report_path)
        digest = report["validation"]["manifest_sha256_named"]
        print(f"{PROTOCOL_NAME}: reports and all 30 manifests verified")
        print(f"named manifest sha256: {digest}")
        return

    report = build_protocol(data_root, protocol_root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    metadata_path = protocol_root.parent / f"{PROTOCOL_NAME}.json"
    metadata_path.write_text(report_text, encoding="utf-8")

    print(f"protocol: {report['protocol_name']} (base seed {SEED})")
    for pair_name, pair_report in report["pairs"].items():
        print(
            f"{pair_name}: seed={pair_report['selection_seed']}, "
            f"train_ids={pair_report['train_ids']}, "
            f"dev_ids={pair_report['dev_ids']}, "
            f"train_imgs={pair_report['train_images']}, "
            f"dev_query={pair_report['dev_query_images']}, "
            f"dev_gallery={pair_report['dev_gallery_images']}"
        )
    print(f"totals: {report['totals']}")
    print(f"named manifest sha256: {report['validation']['manifest_sha256_named']}")
    print(f"metadata: {metadata_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
