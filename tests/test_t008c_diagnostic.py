"""Hand-checkable tests for T008 paired AP statistics."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from reid_fbh.experiments.t008_diagnostic import (
    ordered_query_rows,
    paired_ap_differences,
    paired_bootstrap_mean,
    per_pair_means,
)
from tools import run_t008_dev_diagnostic


def metrics(aps: list[float]) -> dict:
    return {
        "pairs": {
            "pair01": {
                "queries": [
                    {
                        "query_index": 0,
                        "pid": 10,
                        "rank1": 1.0,
                        "ap": aps[0],
                    }
                ]
            },
            "pair02": {
                "queries": [
                    {
                        "query_index": 1,
                        "pid": 20,
                        "rank1": 1.0,
                        "ap": aps[1],
                    },
                    {
                        "query_index": 2,
                        "pid": 21,
                        "rank1": 0.0,
                        "ap": aps[2],
                    },
                ]
            },
        }
    }


class PairedDiagnosticTestCase(unittest.TestCase):
    def test_rows_are_sorted_by_global_query_index(self) -> None:
        rows = ordered_query_rows(metrics([1.0, 0.75, 0.5]))
        self.assertEqual([row["query_index"] for row in rows], [0, 1, 2])
        self.assertEqual([row["pair"] for row in rows], ["pair01", "pair02", "pair02"])

    def test_paired_differences_and_pair_means_are_hand_checkable(self) -> None:
        rows, differences = paired_ap_differences(
            metrics([1.0, 0.75, 0.5]),
            metrics([0.5, 0.5, 0.25]),
        )
        self.assertTrue(
            torch.equal(differences, torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64))
        )
        self.assertAlmostEqual(float(differences.mean()), 1.0 / 3.0)
        pair_means = per_pair_means(rows)
        self.assertEqual(pair_means["pair01"], {"queries": 1, "mean_difference": 0.5})
        self.assertEqual(
            pair_means["pair02"], {"queries": 2, "mean_difference": 0.25}
        )

    def test_constant_effect_has_exact_bootstrap_interval(self) -> None:
        report = paired_bootstrap_mean(
            [0.25, 0.25, 0.25],
            seed=8008,
            resamples=100,
        )
        self.assertEqual(report["mean"], 0.25)
        self.assertEqual(report["lower"], 0.25)
        self.assertEqual(report["upper"], 0.25)

    def test_bootstrap_is_deterministic(self) -> None:
        first = paired_bootstrap_mean([0.0, 0.5, 1.0], seed=8008, resamples=200)
        second = paired_bootstrap_mean([0.0, 0.5, 1.0], seed=8008, resamples=200)
        self.assertEqual(first, second)

    def test_misaligned_queries_are_rejected(self) -> None:
        changed = metrics([0.5, 0.5, 0.25])
        changed["pairs"]["pair02"]["queries"][0]["pid"] = 99
        with self.assertRaisesRegex(ValueError, "do not align"):
            paired_ap_differences(metrics([1.0, 0.75, 0.5]), changed)

    def test_cli_main_passes_the_config_path_to_run(self) -> None:
        expected = Path("custom.yml")
        arguments = mock.Mock(config=expected)
        with mock.patch.object(
            run_t008_dev_diagnostic,
            "parse_args",
            return_value=arguments,
        ), mock.patch.object(
            run_t008_dev_diagnostic,
            "run",
            return_value=0,
        ) as run_mock:
            self.assertEqual(run_t008_dev_diagnostic.main(), 0)
        run_mock.assert_called_once_with(expected)

    def test_dev_and_official_contracts_are_both_frozen(self) -> None:
        for relative in (
            "configs/more/t008_dev_occlusion.yml",
            "configs/more/t008_official_occlusion.yml",
        ):
            spec = yaml.safe_load(Path(relative).read_text(encoding="utf-8"))
            run_t008_dev_diagnostic.validate_contract(spec)
        official = yaml.safe_load(
            Path("configs/more/t008_official_occlusion.yml").read_text(encoding="utf-8")
        )
        official["experiment_id"] = "D001"
        with self.assertRaisesRegex(ValueError, "experiment_matches_split"):
            run_t008_dev_diagnostic.validate_contract(official)

    def test_official_clean_amendment_preserves_both_hardware_references(self) -> None:
        official = yaml.safe_load(
            Path("configs/more/t008_official_occlusion.yml").read_text(encoding="utf-8")
        )
        local = official["expected_clean"]
        server = official["reference_clean_4090d"]
        self.assertEqual(local["query_weighted_rank1"], server["query_weighted_rank1"])
        self.assertNotEqual(local["query_weighted_mAP"], server["query_weighted_mAP"])
        self.assertLess(
            abs(local["query_weighted_mAP"] - server["query_weighted_mAP"]),
            1e-4,
        )
        self.assertEqual(
            official["clean_gate_amendment"][
                "occlusion_conditions_evaluated_before_amendment"
            ],
            0,
        )


if __name__ == "__main__":
    unittest.main()
