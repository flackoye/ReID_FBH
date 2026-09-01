"""Targeted tests for the frozen T008 query occlusion definition."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import Dataset

from reid_fbh.data import (
    T008_OCCLUSION_CONDITIONS,
    OccludedQueryDataset,
    OcclusionCondition,
    apply_query_occlusion,
    mask_height,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class QueryOcclusionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.image = torch.arange(3 * 256 * 128, dtype=torch.float32).reshape(
            3, 256, 128
        )
        self.relative_path = "pair01/camA/camA_id_00100_num_001.png"

    def condition(self, name: str) -> OcclusionCondition:
        return next(item for item in T008_OCCLUSION_CONDITIONS if item.name == name)

    def test_frozen_mask_heights_use_half_up_rule(self) -> None:
        self.assertEqual(mask_height(256, 0.15), 38)
        self.assertEqual(mask_height(256, 0.30), 77)
        self.assertEqual(mask_height(256, 0.45), 115)

    def test_upper_and_lower_boundaries_are_exact(self) -> None:
        upper, upper_meta = apply_query_occlusion(
            self.image,
            relative_path=self.relative_path,
            condition=self.condition("upper_s30"),
        )
        lower, lower_meta = apply_query_occlusion(
            self.image,
            relative_path=self.relative_path,
            condition=self.condition("lower_s30"),
        )
        self.assertEqual((upper_meta["top"], upper_meta["bottom"]), (0, 77))
        self.assertEqual((lower_meta["top"], lower_meta["bottom"]), (179, 256))
        self.assertTrue(torch.equal(upper[:, :77], torch.zeros_like(upper[:, :77])))
        self.assertTrue(torch.equal(lower[:, 179:], torch.zeros_like(lower[:, 179:])))
        self.assertTrue(torch.equal(upper[:, 77:], self.image[:, 77:]))
        self.assertTrue(torch.equal(lower[:, :179], self.image[:, :179]))

    def test_positions_have_identical_area_and_do_not_mutate_input(self) -> None:
        original = self.image.clone()
        areas = []
        for position in ("upper", "lower", "random"):
            _, metadata = apply_query_occlusion(
                self.image,
                relative_path=self.relative_path,
                condition=self.condition(f"{position}_s45"),
            )
            areas.append(metadata["mask_area"])
        self.assertEqual(areas, [115 * 128] * 3)
        self.assertTrue(torch.equal(self.image, original))

    def test_random_position_is_stable_across_processes(self) -> None:
        script = (
            "import json; "
            "from reid_fbh.data import T008_OCCLUSION_CONDITIONS, apply_query_occlusion; "
            "import torch; "
            "c=next(x for x in T008_OCCLUSION_CONDITIONS if x.name=='random_s30'); "
            "_,m=apply_query_occlusion(torch.ones(3,256,128), "
            "relative_path='pair01/camA/camA_id_00100_num_001.png', condition=c); "
            "print(json.dumps({'top':m['top'],'bottom':m['bottom']}))"
        )
        outputs = []
        for _ in range(2):
            completed = subprocess.run(
                [sys.executable, "-c", script],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            outputs.append(json.loads(completed.stdout))
        self.assertEqual(outputs[0], outputs[1])
        self.assertGreaterEqual(outputs[0]["top"], 0)
        self.assertLessEqual(outputs[0]["bottom"], 256)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            apply_query_occlusion(
                torch.ones(1, 3, 256, 128),
                relative_path=self.relative_path,
                condition=self.condition("upper_s15"),
            )
        with self.assertRaisesRegex(TypeError, "floating-point"):
            apply_query_occlusion(
                torch.ones(3, 256, 128, dtype=torch.uint8),
                relative_path=self.relative_path,
                condition=self.condition("upper_s15"),
            )
        with self.assertRaisesRegex(ValueError, "strictly between"):
            mask_height(256, 1.0)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            apply_query_occlusion(
                torch.ones(3, 256, 128),
                relative_path=self.relative_path,
                condition=OcclusionCondition("bad_s15", "center", 0.15),
            )

    def test_dataset_wrapper_changes_only_image_and_adds_metadata(self) -> None:
        class OneSampleDataset(Dataset):
            def __len__(self) -> int:
                return 1

            def __getitem__(self, index: int) -> dict:
                return {
                    "image": torch.ones(3, 256, 128),
                    "relative_path": "pair01/camA/camA_id_00100_num_001.png",
                    "original_pid": 100,
                }

        base = OneSampleDataset()
        wrapped = OccludedQueryDataset(base, self.condition("upper_s15"))
        sample = wrapped[0]
        self.assertEqual(sample["original_pid"], 100)
        self.assertEqual(sample["occlusion"]["mask_height"], 38)
        self.assertTrue(torch.equal(sample["image"][:, :38], torch.zeros(3, 38, 128)))
        self.assertTrue(torch.equal(base[0]["image"], torch.ones(3, 256, 128)))


if __name__ == "__main__":
    unittest.main()
