"""Pure contract tests for the S002 fixed-batch overfit smoke."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from reid_fbh.experiments import (
    S002_CONTRACT,
    select_fixed_overfit_indices,
    smoke_config_fingerprint,
    summarize_overfit_steps,
)


class FixedBatchSelectionTestCase(unittest.TestCase):
    def test_selection_is_two_pids_with_two_stable_indices_each(self) -> None:
        records = [
            SimpleNamespace(pid=2),
            SimpleNamespace(pid=1),
            SimpleNamespace(pid=2),
            SimpleNamespace(pid=1),
            SimpleNamespace(pid=3),
            SimpleNamespace(pid=3),
        ]
        selection = select_fixed_overfit_indices(records)
        self.assertEqual(selection["pids"], [1, 2])
        self.assertEqual(selection["indices"], [1, 3, 0, 2])

    def test_selection_rejects_insufficient_eligible_identities(self) -> None:
        records = [SimpleNamespace(pid=1), SimpleNamespace(pid=1), SimpleNamespace(pid=2)]
        with self.assertRaisesRegex(ValueError, "only 1 identities"):
            select_fixed_overfit_indices(records)


class OverfitAcceptanceTestCase(unittest.TestCase):
    @staticmethod
    def reports(initial_loss: float, final_loss: float, final_accuracy: float):
        total = int(S002_CONTRACT["steps_before_resume"]) + int(
            S002_CONTRACT["steps_after_resume"]
        )
        reports = []
        for step in range(total):
            fraction = step / (total - 1)
            loss = initial_loss + fraction * (final_loss - initial_loss)
            accuracy = final_accuracy if step >= total - 5 else 0.0
            reports.append({"total_loss": loss, "id_accuracy": accuracy})
        return reports

    def test_pre_registered_loss_and_accuracy_checks_pass(self) -> None:
        summary = summarize_overfit_steps(self.reports(8.0, 1.0, 1.0))
        self.assertTrue(summary["passed"])
        self.assertTrue(all(summary["checks"].values()))

    def test_weak_loss_drop_and_accuracy_fail(self) -> None:
        summary = summarize_overfit_steps(self.reports(8.0, 6.0, 0.5))
        self.assertFalse(summary["passed"])
        self.assertFalse(summary["checks"]["final_loss_at_most_half_initial"])
        self.assertFalse(summary["checks"]["final_id_accuracy_at_least_75_percent"])

    def test_smoke_fingerprint_binds_contract_to_baseline(self) -> None:
        self.assertNotEqual(smoke_config_fingerprint("a"), smoke_config_fingerprint("b"))
        self.assertEqual(smoke_config_fingerprint("a"), smoke_config_fingerprint("a"))


if __name__ == "__main__":
    unittest.main()
