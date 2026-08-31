"""Pure contract tests for the T007-C/S003 server smoke."""

from __future__ import annotations

import unittest

from reid_fbh.experiments import summarize_server_timing, validate_pk_batch


class ServerBatchContractTestCase(unittest.TestCase):
    def test_16p4k_batch_passes(self) -> None:
        pids = [pid for pid in range(16) for _ in range(4)]
        result = validate_pk_batch(pids, [64, 3, 256, 128])
        self.assertTrue(result["passed"])
        self.assertTrue(all(result["checks"].values()))

    def test_wrong_shape_and_identity_counts_fail(self) -> None:
        result = validate_pk_batch([0] * 64, [64, 3, 224, 224])
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["image_shape_is_64x3x256x128"])
        self.assertFalse(result["checks"]["has_16_identities"])


class ServerTimingTestCase(unittest.TestCase):
    def test_training_only_estimate_uses_measured_updates(self) -> None:
        result = summarize_server_timing(
            [
                {"steps": 10, "images": 640, "seconds": 20.0},
                {"steps": 5, "images": 320, "seconds": 10.0},
            ],
            train_steps_per_epoch=122,
            epochs=120,
            hourly_cny=1.88,
        )
        self.assertEqual(result["measured_steps"], 15)
        self.assertEqual(result["images_per_second"], 32.0)
        self.assertEqual(result["estimated_training_seconds_per_epoch"], 244.0)
        self.assertAlmostEqual(
            result["estimated_training_only_cny"], 244 * 120 / 3600 * 1.88
        )
        self.assertAlmostEqual(
            result["estimated_three_seed_training_only_cny"],
            3 * 244 * 120 / 3600 * 1.88,
        )

    def test_empty_measurement_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            summarize_server_timing(
                [], train_steps_per_epoch=122, epochs=120, hourly_cny=1.88
            )


if __name__ == "__main__":
    unittest.main()
