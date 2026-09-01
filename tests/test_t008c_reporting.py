from __future__ import annotations

import unittest

from tools.report_t008_diagnostic import hypothesis_decision, render_aggregate_svg


def summary_fixture() -> dict:
    gap_values = {"s15": 0.03, "s30": 0.07, "s45": 0.18}
    summary = {
        "condition_analysis": {},
        "upper_lower_gap": {},
    }
    for strength in ("s15", "s30", "s45"):
        for position, delta in (("upper", 0.10), ("random", 0.06), ("lower", 0.03)):
            summary["condition_analysis"][f"{position}_{strength}"] = {
                "delta_query_weighted_mAP": delta
            }
        summary["upper_lower_gap"][strength] = {
            "paired_ap_bootstrap": {
                "mean": gap_values[strength],
                "lower": 0.01,
                "upper": 0.20,
            },
            "per_pair_gap": {
                f"pair{index:02d}": {"mean_difference": 0.01 if index <= 4 else -0.01}
                for index in range(1, 7)
            },
        }
    return summary


class T008ReportingTestCase(unittest.TestCase):
    def test_pre_registered_rule_is_machine_checked(self) -> None:
        decision = hypothesis_decision(summary_fixture())
        self.assertEqual(decision["classification"], "supports_H1")
        self.assertEqual(decision["significant_strengths"], ["s15", "s30", "s45"])
        self.assertTrue(decision["pair_agreement_passes_at_significant_strengths"])

    def test_pair_agreement_failure_rejects_support(self) -> None:
        summary = summary_fixture()
        summary["upper_lower_gap"]["s30"]["per_pair_gap"]["pair04"] = {
            "mean_difference": -0.01
        }
        decision = hypothesis_decision(summary)
        self.assertEqual(decision["classification"], "does_not_meet_H1_support_rule")

    def test_dependency_free_chart_is_svg(self) -> None:
        chart = render_aggregate_svg(summary_fixture())
        self.assertIn("<svg", chart)
        self.assertIn("upper", chart)
        self.assertIn("random", chart)
        self.assertIn("lower", chart)


if __name__ == "__main__":
    unittest.main()
