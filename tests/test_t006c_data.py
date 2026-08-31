"""Unit tests for the T006-C MoRe Dataset and PK sampler."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from reid_fbh.data import MoreDataset, PKBatchSampler, collate_more, make_more_transform


class MoreDatasetTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)
        relative_paths = [
            "pair01/camA/camA_id_00100_num_001.png",
            "pair01/camB/camB_id_00100_num_001.png",
            "pair01/camA/camA_id_00200_num_001.png",
            "pair01/camB/camB_id_00200_num_001.png",
        ]
        for index, relative_path in enumerate(relative_paths):
            path = self.root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (24, 32), color=(20 * index, 40, 80)).save(path)
        self.manifest = self.root / "train.txt"
        self.manifest.write_text("\n".join(relative_paths) + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_train_relabel_is_contiguous_and_preserves_original_pid(self) -> None:
        dataset = MoreDataset(
            self.root,
            [self.manifest],
            make_more_transform(train=False),
            relabel=True,
        )
        self.assertEqual(dataset.pid_map, {100: 0, 200: 1})
        first = dataset[0]
        self.assertEqual(first["pid"], 0)
        self.assertEqual(first["original_pid"], 100)
        self.assertEqual(first["camera"], "A")
        self.assertEqual(first["camera_id"], 0)
        self.assertEqual(first["pair_id"], 1)
        self.assertEqual(tuple(first["image"].shape), (3, 256, 128))

    def test_eval_transform_and_loader_order_are_deterministic(self) -> None:
        dataset = MoreDataset(
            self.root,
            [self.manifest],
            make_more_transform(train=False),
            relabel=False,
        )
        self.assertTrue(torch.equal(dataset[0]["image"], dataset[0]["image"]))
        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            collate_fn=collate_more,
        )
        batch = next(iter(loader))
        self.assertEqual(batch["relative_paths"], tuple(record.relative_path for record in dataset.records))
        self.assertEqual(tuple(batch["images"].shape), (4, 3, 256, 128))
        self.assertEqual(batch["pids"].tolist(), [100, 100, 200, 200])
        self.assertEqual(batch["original_pids"].tolist(), [100, 100, 200, 200])
        self.assertEqual(batch["cameras"], ("A", "B", "A", "B"))


class PKBatchSamplerTestCase(unittest.TestCase):
    def test_each_batch_has_p_identities_and_k_instances(self) -> None:
        pids = [0, 0, 1, 1, 2, 2, 3, 3]
        sampler = PKBatchSampler(
            pids,
            identities_per_batch=2,
            instances_per_identity=2,
            seed=42,
        )
        first_pass = list(iter(sampler))
        second_pass = list(iter(sampler))
        self.assertEqual(first_pass, second_pass)
        self.assertEqual(len(first_pass), 2)
        for batch_indices in first_pass:
            counts = Counter(pids[index] for index in batch_indices)
            self.assertEqual(len(counts), 2)
            self.assertEqual(sorted(counts.values()), [2, 2])

    def test_identity_with_one_image_is_sampled_with_replacement(self) -> None:
        pids = [0, 1, 1]
        sampler = PKBatchSampler(
            pids,
            identities_per_batch=2,
            instances_per_identity=2,
            seed=7,
        )
        batch_indices = next(iter(sampler))
        counts = Counter(pids[index] for index in batch_indices)
        self.assertEqual(counts, {0: 2, 1: 2})


if __name__ == "__main__":
    unittest.main()

