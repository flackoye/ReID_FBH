"""Hand-calculable tests for the frozen MoRe evaluator."""

from __future__ import annotations

import unittest

import torch

from reid_fbh.evaluation import evaluate_more


class MoreEvaluatorTestCase(unittest.TestCase):
    def test_two_pair_nonperfect_example_pins_both_aggregations(self) -> None:
        # pair01 has one failed Rank-1 query whose positive is at rank 2.
        # pair02 has two perfect queries. Different query counts make the
        # query-weighted and pair-macro results intentionally unequal.
        query_features = torch.tensor([[0.0], [0.0], [10.0]])
        query_pids = [10, 20, 21]
        query_pairs = [1, 2, 2]
        gallery_features = torch.tensor([[0.1], [0.2], [0.1], [9.9], [5.0]])
        gallery_pids = [99, 10, 20, 21, 99]
        gallery_pairs = [1, 1, 2, 2, 2]

        result = evaluate_more(
            query_features,
            query_pids,
            query_pairs,
            gallery_features,
            gallery_pids,
            gallery_pairs,
            metric="euclidean",
            expected_pairs=(1, 2),
        )

        self.assertEqual(result["pairs"]["pair01"]["queries"][0]["positive_ranks"], [2])
        self.assertAlmostEqual(result["pairs"]["pair01"]["rank1"], 0.0)
        self.assertAlmostEqual(result["pairs"]["pair01"]["mAP"], 0.5)
        self.assertAlmostEqual(result["pairs"]["pair02"]["rank1"], 1.0)
        self.assertAlmostEqual(result["pairs"]["pair02"]["mAP"], 1.0)
        self.assertAlmostEqual(result["query_weighted"]["rank1"], 2 / 3)
        self.assertAlmostEqual(result["query_weighted"]["mAP"], 5 / 6)
        self.assertAlmostEqual(result["macro"]["rank1"], 1 / 2)
        self.assertAlmostEqual(result["macro"]["mAP"], 3 / 4)

    def test_multishot_average_precision_uses_every_positive_rank(self) -> None:
        result = evaluate_more(
            torch.tensor([[0.0]]),
            [7],
            [1],
            torch.tensor([[0.1], [0.2], [0.3], [0.4]]),
            [8, 7, 9, 7],
            [1, 1, 1, 1],
            metric="euclidean",
            expected_pairs=(1,),
        )
        query = result["pairs"]["pair01"]["queries"][0]
        self.assertEqual(query["positive_ranks"], [2, 4])
        self.assertAlmostEqual(query["ap"], ((1 / 2) + (2 / 4)) / 2)

    def test_gallery_from_other_pair_cannot_affect_ranking(self) -> None:
        result = evaluate_more(
            torch.tensor([[0.0]]),
            [1],
            [1],
            torch.tensor([[5.0], [0.0]]),
            [1, 999],
            [1, 2],
            metric="euclidean",
            expected_pairs=(1,),
        )
        self.assertEqual(result["pairs"]["pair01"]["num_gallery"], 1)
        self.assertEqual(result["pairs"]["pair01"]["rank1"], 1.0)

    def test_query_without_same_pair_positive_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "has no gallery positive"):
            evaluate_more(
                torch.tensor([[0.0]]),
                [1],
                [1],
                torch.tensor([[0.1]]),
                [2],
                [1],
                metric="euclidean",
                expected_pairs=(1,),
            )

    def test_nan_feature_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            evaluate_more(
                torch.tensor([[float("nan")]]),
                [1],
                [1],
                torch.tensor([[0.1]]),
                [1],
                [1],
                expected_pairs=(1,),
            )

    def test_missing_expected_pair_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "query pair coverage"):
            evaluate_more(
                torch.tensor([[0.0]]),
                [1],
                [1],
                torch.tensor([[0.1]]),
                [1],
                [1],
                expected_pairs=(1, 2),
            )


if __name__ == "__main__":
    unittest.main()
