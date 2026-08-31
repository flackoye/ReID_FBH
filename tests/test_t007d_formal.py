"""Targeted guards for T007-D formal baseline execution."""

from __future__ import annotations

import unittest

from reid_fbh.experiments.t007_formal import (
    FORMAL_SEEDS,
    validate_formal_cuda,
    validate_formal_git,
    validate_formal_preflight,
)


class FormalRuntimeGuardTestCase(unittest.TestCase):
    def test_seed_contract_is_frozen(self) -> None:
        self.assertEqual(FORMAL_SEEDS, {"E001": 42, "E002": 43, "E003": 44})

    def test_formal_git_requires_clean_main_commit(self) -> None:
        validate_formal_git(
            "E001", {"branch": "main", "commit": "abc", "dirty": False}
        )
        for state in (
            {"branch": "main", "commit": "abc", "dirty": True},
            {"branch": "", "commit": "abc", "dirty": False},
            {"branch": "main", "commit": None, "dirty": False},
        ):
            with self.subTest(state=state), self.assertRaises(RuntimeError):
                validate_formal_git("E001", state)

    def test_formal_cuda_requires_exactly_one_visible_device(self) -> None:
        validate_formal_cuda("E001", 1)
        for count in (0, 2, 12):
            with self.subTest(count=count), self.assertRaises(RuntimeError):
                validate_formal_cuda("E001", count)

    def test_nonformal_runs_are_not_constrained_by_formal_guards(self) -> None:
        validate_formal_git("S003", {})
        validate_formal_cuda("S003", 0)

    def test_paid_run_must_match_no_gpu_preflight(self) -> None:
        report = {
            "status": "pass",
            "experiment_id": "E001",
            "seed": 42,
            "git": {"commit": "abc"},
            "config_sha256": "config",
            "protocol_sha256": "protocol",
            "pretrained_weight_sha256": "weight",
        }
        kwargs = {
            "seed": 42,
            "git_commit": "abc",
            "config_sha256": "config",
            "protocol_sha256": "protocol",
            "pretrained_weight_sha256": "weight",
        }
        validate_formal_preflight("E001", report, **kwargs)
        for key, value in (
            ("seed", 43),
            ("config_sha256", "changed"),
            ("protocol_sha256", "changed"),
        ):
            changed = dict(report)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                validate_formal_preflight("E001", changed, **kwargs)


if __name__ == "__main__":
    unittest.main()
