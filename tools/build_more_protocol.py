"""Build the deterministic MoRe A-to-B, per-camera-pair protocol.

This script does not copy images. It reads the official ``test_files.txt``
split and writes relative-path query/gallery manifests for each camera pair.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from audit_more import parse_entry


PROTOCOL_NAME = "MORE-A2B-PERPAIR-v1"
EXPECTED_PAIRS = tuple(range(1, 7))


def read_test_records(data_root: Path) -> list[dict]:
    """Read and parse all non-empty entries in the official test split."""
    split_path = data_root / "test_files.txt"
    lines = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return [parse_entry(line) for line in lines]


def write_manifest(path: Path, image_paths: list[str]) -> None:
    """Write one relative image path per line with stable ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(sorted(image_paths)) + "\n"
    path.write_text(text, encoding="utf-8")


def describe_counts(values: collections.Counter) -> dict:
    """Summarize how many images each identity has."""
    counts = list(values.values())
    return {
        "minimum": min(counts),
        "maximum": max(counts),
        "mean": round(sum(counts) / len(counts), 4),
    }


def build_protocol(data_root: Path, protocol_root: Path) -> dict:
    """Create per-pair manifests and return a machine-readable audit report."""
    records = read_test_records(data_root)
    found_pairs = sorted({record["pair"] for record in records})
    if found_pairs != list(EXPECTED_PAIRS):
        raise ValueError(
            f"Expected pairs {list(EXPECTED_PAIRS)}, found {found_pairs}"
        )

    missing_files = [
        record["path"]
        for record in records
        if not (data_root / record["path"]).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"The test split references {len(missing_files)} missing images"
        )

    pair_reports = {}
    total_query_images = 0
    total_gallery_images = 0
    total_identities = 0
    all_manifest_paths: list[str] = []
    pid_to_pairs: dict[int, set[int]] = collections.defaultdict(set)

    for pair in EXPECTED_PAIRS:
        pair_records = [record for record in records if record["pair"] == pair]
        query_records = [record for record in pair_records if record["cam"] == "A"]
        gallery_records = [record for record in pair_records if record["cam"] == "B"]

        query_paths = [record["path"] for record in query_records]
        gallery_paths = [record["path"] for record in gallery_records]
        query_pid_counts = collections.Counter(record["pid"] for record in query_records)
        gallery_pid_counts = collections.Counter(record["pid"] for record in gallery_records)
        query_pids = set(query_pid_counts)
        gallery_pids = set(gallery_pid_counts)

        if query_pids != gallery_pids:
            query_only = sorted(query_pids - gallery_pids)
            gallery_only = sorted(gallery_pids - query_pids)
            raise ValueError(
                f"pair{pair:02d} PID mismatch: "
                f"query-only={query_only}, gallery-only={gallery_only}"
            )

        query_manifest = protocol_root / f"pair{pair:02d}" / "query.txt"
        gallery_manifest = protocol_root / f"pair{pair:02d}" / "gallery.txt"
        write_manifest(query_manifest, query_paths)
        write_manifest(gallery_manifest, gallery_paths)
        all_manifest_paths.extend(query_paths)
        all_manifest_paths.extend(gallery_paths)

        for pid in query_pids:
            pid_to_pairs[pid].add(pair)

        pair_name = f"pair{pair:02d}"
        pair_reports[pair_name] = {
            "query_camera": "camA",
            "gallery_camera": "camB",
            "query_images": len(query_records),
            "gallery_images": len(gallery_records),
            "identity_count": len(query_pids),
            "query_images_per_identity": describe_counts(query_pid_counts),
            "gallery_images_per_identity": describe_counts(gallery_pid_counts),
            "all_query_identities_have_gallery_matches": True,
            "query_manifest": f"protocols/more/{pair_name}/query.txt",
            "gallery_manifest": f"protocols/more/{pair_name}/gallery.txt",
        }
        total_query_images += len(query_records)
        total_gallery_images += len(gallery_records)
        total_identities += len(query_pids)

    duplicate_manifest_paths = len(all_manifest_paths) - len(set(all_manifest_paths))
    cross_pair_pids = sorted(
        pid for pid, pairs in pid_to_pairs.items() if len(pairs) > 1
    )

    example_pid = 3579
    example_query = sorted(
        record["path"]
        for record in records
        if record["pair"] == 1
        and record["cam"] == "A"
        and record["pid"] == example_pid
    )
    example_gallery = sorted(
        record["path"]
        for record in records
        if record["pair"] == 1
        and record["cam"] == "B"
        and record["pid"] == example_pid
    )

    return {
        "protocol_name": PROTOCOL_NAME,
        "source_split": "test_files.txt",
        "paper_fact": (
            "For each camera pair, one camera is probe/query and the other is gallery."
        ),
        "implementation_choices": {
            "direction": "camA_to_camB",
            "evaluation_scope": "within_each_pair",
            "distractors_included": False,
            "pair_metric_aggregation": "not_fixed_report_each_pair_first",
        },
        "totals": {
            "query_images": total_query_images,
            "gallery_images": total_gallery_images,
            "identity_count": total_identities,
            "pair_count": len(EXPECTED_PAIRS),
        },
        "pairs": pair_reports,
        "example_pid_3579": {
            "pair": "pair01",
            "query_images": example_query,
            "correct_gallery_images": example_gallery,
        },
        "validation": {
            "missing_source_images": 0,
            "duplicate_manifest_paths": duplicate_manifest_paths,
            "cross_pair_identity_count": len(cross_pair_pids),
            "cross_pair_identity_ids": cross_pair_pids,
            "all_query_identities_have_gallery_matches": True,
        },
        "known_ambiguities": [
            "The paper does not state which side is probe: camA or camB.",
            "The paper does not state how six pair-level metrics are aggregated.",
            "The dataset package does not include official evaluation code.",
            "The global mapping from pair-local camera labels to ten physical cameras is unknown.",
        ],
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build the MORE-A2B-PERPAIR-v1 query/gallery manifests"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=project_root / "MoRe" / "MoRe - Final Version",
        help="Path to the extracted MoRe - Final Version directory",
    )
    parser.add_argument(
        "--protocol-root",
        type=Path,
        default=project_root / "protocols" / "more",
        help="Directory for generated per-pair manifests",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=project_root / "reports" / "t004_more_protocol.json",
        help="Path for the JSON audit report",
    )
    args = parser.parse_args()

    report = build_protocol(args.data_root.resolve(), args.protocol_root.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"protocol: {report['protocol_name']}")
    for pair_name, pair_report in report["pairs"].items():
        print(
            f"{pair_name}: query={pair_report['query_images']}, "
            f"gallery={pair_report['gallery_images']}, "
            f"identities={pair_report['identity_count']}"
        )
    totals = report["totals"]
    print(
        f"total audit: query={totals['query_images']}, "
        f"gallery={totals['gallery_images']}, "
        f"identities={totals['identity_count']}"
    )
    print(f"report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
