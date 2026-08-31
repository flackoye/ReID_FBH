"""T006-B protocol tests for MORE-A2B-PERPAIR-v2.

Run with the project environment from the repository root:

    python -m unittest tests.test_t006b_protocol -v

These tests pin the frozen protocol facts: identity exclusivity, path
existence, camera direction, no duplicates, every query has a gallery
positive, and deterministic reconstruction. They deliberately cover pairs of
different sizes so that query-weighted and macro aggregation would differ.
"""

from __future__ import annotations

import collections
import json
import shutil
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from build_more_protocol_v2 import (  # noqa: E402
    ENTRY_PATTERN,
    PROTOCOL_NAME,
    SEED,
    check_protocol,
    manifest_text,
    n_dev_for,
    parse_entry,
)

DATA_ROOT = PROJECT_ROOT / "MoRe" / "MoRe - Final Version"
PROTOCOL_ROOT = PROJECT_ROOT / "protocols" / "more" / "MORE-A2B-PERPAIR-v2"
REPORT_PATH = PROJECT_ROOT / "reports" / "t006_more_protocol.json"
EXPECTED_PAIRS = tuple(range(1, 7))
MANIFEST_NAMES = (
    "train.txt",
    "dev_query.txt",
    "dev_gallery.txt",
    "official_query.txt",
    "official_gallery.txt",
)


def read_split(split: str) -> list[dict]:
    lines = [
        line.strip()
        for line in (DATA_ROOT / f"{split}_files.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip()
    ]
    return [parse_entry(line) for line in lines]


def read_manifest(pair: int, name: str) -> list[str]:
    path = PROTOCOL_ROOT / f"pair{pair:02d}" / name
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return lines


def load_report() -> dict:
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


class ProtocolFixturesTestCase(unittest.TestCase):
    """Fail fast with a clear message when the protocol was never built."""

    def test_00_prerequisites_exist(self) -> None:
        self.assertTrue(
            DATA_ROOT.is_dir(), f"MoRe data root missing: {DATA_ROOT}"
        )
        self.assertTrue(
            REPORT_PATH.is_file(), f"protocol report missing: {REPORT_PATH}"
        )
        for pair in EXPECTED_PAIRS:
            for name in MANIFEST_NAMES:
                path = PROTOCOL_ROOT / f"pair{pair:02d}" / name
                self.assertTrue(path.is_file(), f"manifest missing: {path}")


class FrozenRuleTestCase(unittest.TestCase):
    """Pin the frozen split sizes and seed-derived dev selections."""

    def test_n_dev_rule_matches_frozen_table(self) -> None:
        expected = {1: 13, 2: 5, 3: 6, 4: 161, 5: 118, 6: 81}
        for pair, expected_dev in expected.items():
            train_ids = {
                record["pid"]
                for record in read_split("train")
                if record["pair"] == pair
            }
            self.assertEqual(n_dev_for(len(train_ids)), expected_dev)

    def test_report_declares_v2_seed_and_exclusivity(self) -> None:
        report = load_report()
        self.assertEqual(report["protocol_name"], PROTOCOL_NAME)
        self.assertEqual(report["seed"], SEED)
        self.assertEqual(report["seed_details"]["base_seed"], SEED)
        self.assertEqual(
            report["seed_details"]["strategy"],
            "pair_seed = base_seed + pair_index",
        )
        self.assertEqual(
            report["seed_details"]["pair_seeds"],
            {f"pair{pair:02d}": SEED + pair for pair in EXPECTED_PAIRS},
        )
        self.assertEqual(
            report["exclusivity"]["train_official_test_pid_intersection"], []
        )
        self.assertEqual(
            report["exclusivity"]["dev_official_test_pid_intersection"], []
        )

    def test_metadata_mirror_matches_report(self) -> None:
        metadata_path = (
            PROTOCOL_ROOT.parent / f"{PROTOCOL_NAME}.json"
        )
        self.assertTrue(metadata_path.is_file())
        self.assertEqual(
            json.loads(metadata_path.read_text(encoding="utf-8")),
            load_report(),
            "frozen-rules metadata drifted from the reports/ mirror",
        )

    def test_per_pair_counts_match_report(self) -> None:
        report = load_report()
        for pair in EXPECTED_PAIRS:
            pair_name = f"pair{pair:02d}"
            expected_dev = {1: 13, 2: 5, 3: 6, 4: 161, 5: 118, 6: 81}[pair]
            self.assertEqual(
                report["pairs"][pair_name]["dev_ids"],
                expected_dev,
                f"{pair_name} dev id count drifted",
            )
            self.assertEqual(
                report["pairs"][pair_name]["train_ids"] + expected_dev,
                {
                    1: 63,
                    2: 23,
                    3: 29,
                    4: 804,
                    5: 589,
                    6: 405,
                }[pair],
                f"{pair_name} total identity count drifted",
            )
            self.assertEqual(
                report["pairs"][pair_name]["official_test_ids"],
                {
                    1: 74,
                    2: 27,
                    3: 34,
                    4: 831,
                    5: 577,
                    6: 371,
                }[pair],
                f"{pair_name} official test identity count drifted",
            )
        self.assertEqual(report["totals"]["official_test_ids"], 1914)


class ExclusivityTestCase(unittest.TestCase):
    """train/dev/test identities must be pairwise disjoint."""

    def test_train_dev_pid_disjoint(self) -> None:
        for pair in EXPECTED_PAIRS:
            train_lines = read_manifest(pair, "train.txt")
            train_pids = {
                int(ENTRY_PATTERN.fullmatch(line).group("pid"))
                for line in train_lines
            }
            dev_lines = read_manifest(pair, "dev_query.txt") + read_manifest(
                pair, "dev_gallery.txt"
            )
            dev_pids = {
                int(ENTRY_PATTERN.fullmatch(line).group("pid"))
                for line in dev_lines
            }
            self.assertEqual(
                train_pids & dev_pids,
                set(),
                f"pair{pair:02d} train/dev PID overlap",
            )

    def test_dev_official_test_pid_disjoint(self) -> None:
        train_pids = {
            record["pid"] for record in read_split("train")
        }
        test_pids = {record["pid"] for record in read_split("test")}
        self.assertEqual(train_pids & test_pids, set())
        # dev ids are drawn from train, so disjointness from test follows;
        # assert it explicitly anyway using the recorded dev selections.
        report = load_report()
        for pair in EXPECTED_PAIRS:
            dev_ids = set(report["pairs"][f"pair{pair:02d}"]["dev_identity_ids"])
            self.assertEqual(dev_ids & test_pids, set())


class ManifestIntegrityTestCase(unittest.TestCase):
    """Paths exist, direction is camA->camB, and nothing is duplicated."""

    def test_all_manifest_paths_exist_on_disk(self) -> None:
        missing = []
        for pair in EXPECTED_PAIRS:
            for name in MANIFEST_NAMES:
                for line in read_manifest(pair, name):
                    if not (DATA_ROOT / line).is_file():
                        missing.append(line)
        self.assertEqual(missing, [], f"{len(missing)} missing image paths")

    def test_direction_and_no_duplicates(self) -> None:
        for pair in EXPECTED_PAIRS:
            dev_q = read_manifest(pair, "dev_query.txt")
            dev_g = read_manifest(pair, "dev_gallery.txt")
            off_q = read_manifest(pair, "official_query.txt")
            off_g = read_manifest(pair, "official_gallery.txt")
            for name, lines, cams in (
                ("dev_query", dev_q, "A"),
                ("dev_gallery", dev_g, "B"),
                ("official_query", off_q, "A"),
                ("official_gallery", off_g, "B"),
            ):
                for line in lines:
                    match = ENTRY_PATTERN.fullmatch(line)
                    self.assertIsNotNone(match, f"unparseable {name} line {line!r}")
                    self.assertEqual(
                        match.group("cam"),
                        cams,
                        f"{name} contains cam{match.group('cam')} entry",
                    )
                self.assertEqual(
                    len(lines),
                    len(set(lines)),
                    f"{name} has duplicate entries",
                )
            # train manifest may contain both cameras but no duplicates.
            train_lines = read_manifest(pair, "train.txt")
            self.assertEqual(len(train_lines), len(set(train_lines)))

    def test_official_manifests_match_t004_v1(self) -> None:
        for pair in EXPECTED_PAIRS:
            v1_root = PROJECT_ROOT / "protocols" / "more" / f"pair{pair:02d}"
            self.assertEqual(
                read_manifest(pair, "official_query.txt"),
                [
                    line.strip()
                    for line in (v1_root / "query.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if line.strip()
                ],
                f"pair{pair:02d} official query drifted from T004 v1",
            )
            self.assertEqual(
                read_manifest(pair, "official_gallery.txt"),
                [
                    line.strip()
                    for line in (v1_root / "gallery.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if line.strip()
                ],
                f"pair{pair:02d} official gallery drifted from T004 v1",
            )

    def test_every_dev_query_has_gallery_positive(self) -> None:
        for pair in EXPECTED_PAIRS:
            query_pids = {
                int(ENTRY_PATTERN.fullmatch(line).group("pid"))
                for line in read_manifest(pair, "dev_query.txt")
            }
            gallery_pids = {
                int(ENTRY_PATTERN.fullmatch(line).group("pid"))
                for line in read_manifest(pair, "dev_gallery.txt")
            }
            self.assertEqual(
                query_pids - gallery_pids,
                set(),
                f"pair{pair:02d} dev query ids without gallery positive",
            )

    def test_dev_selection_covers_both_cameras(self) -> None:
        for pair in EXPECTED_PAIRS:
            train_cam_pids = collections.defaultdict(set)
            for record in read_split("train"):
                if record["pair"] == pair:
                    train_cam_pids[record["cam"]].add(record["pid"])
            report = load_report()
            dev_ids = report["pairs"][f"pair{pair:02d}"]["dev_identity_ids"]
            for cam in ("A", "B"):
                missing = set(dev_ids) - train_cam_pids[cam]
                self.assertEqual(
                    missing,
                    set(),
                    f"pair{pair:02d} dev ids without cam{cam} images: {sorted(missing)[:5]}",
                )


class DeterminismTestCase(unittest.TestCase):
    """Rebuilding must reproduce the recorded manifest/report bytes."""

    def test_rebuild_from_seed42_matches_recorded(self) -> None:
        from build_more_protocol_v2 import build_protocol

        live = build_protocol(DATA_ROOT, None)
        disk = load_report()
        live_hash = live["validation"]["manifest_sha256_named"]
        disk_hash = disk["validation"]["manifest_sha256_named"]
        self.assertIsNotNone(live_hash)
        self.assertEqual(
            live_hash,
            disk_hash,
            "manifest content hash changed for identical inputs",
        )
        self.assertEqual(live, disk, "protocol report content drifted")

    def _copy_protocol_fixture(self, temp_root: Path) -> tuple[Path, Path]:
        protocol_root = temp_root / "protocols" / "more" / PROTOCOL_NAME
        protocol_root.parent.mkdir(parents=True)
        shutil.copytree(PROTOCOL_ROOT, protocol_root)
        shutil.copy2(
            PROTOCOL_ROOT.parent / f"{PROTOCOL_NAME}.json",
            protocol_root.parent / f"{PROTOCOL_NAME}.json",
        )
        report_path = temp_root / "reports" / "t006_more_protocol.json"
        report_path.parent.mkdir(parents=True)
        shutil.copy2(REPORT_PATH, report_path)
        return protocol_root, report_path

    def test_check_rejects_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            protocol_root, report_path = self._copy_protocol_fixture(Path(directory))
            (protocol_root / "pair02" / "dev_query.txt").unlink()
            with self.assertRaisesRegex(ValueError, "manifest missing"):
                check_protocol(DATA_ROOT, protocol_root, report_path)

    def test_check_rejects_corrupted_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            protocol_root, report_path = self._copy_protocol_fixture(Path(directory))
            path = protocol_root / "pair02" / "dev_query.txt"
            path.write_text(path.read_text(encoding="utf-8") + "corruption\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest content drift"):
                check_protocol(DATA_ROOT, protocol_root, report_path)

    def test_manifest_text_is_sorted_and_stable(self) -> None:
        for pair in EXPECTED_PAIRS:
            for name in MANIFEST_NAMES:
                lines = read_manifest(pair, name)
                self.assertEqual(lines, sorted(lines), f"{name} not sorted")

    def test_parser_rejects_camera_label_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "camera directory/filename mismatch"):
            parse_entry("pair1/camA/camB_id_1_num_1.png")


class CoverageTestCase(unittest.TestCase):
    """Guarantee non-degenerate evaluation examples for later checkpoints."""

    def test_pairs_span_different_query_scales(self) -> None:
        report = load_report()
        dev_query_counts = [
            report["pairs"][f"pair{pair:02d}"]["dev_query_images"]
            for pair in EXPECTED_PAIRS
        ]
        self.assertGreater(
            max(dev_query_counts) - min(dev_query_counts),
            0,
            "dev query counts identical across pairs; "
            "query-weighted and macro aggregation could not differ",
        )
        self.assertGreaterEqual(
            min(dev_query_counts), 1, "a pair has no dev query images"
        )


if __name__ == "__main__":
    unittest.main()
