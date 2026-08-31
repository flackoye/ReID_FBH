"""Frozen identities and runtime guards for T007 formal baseline runs."""

from __future__ import annotations

from typing import Any


FORMAL_SEEDS = {"E001": 42, "E002": 43, "E003": 44}


def validate_formal_git(experiment_id: str, state: dict[str, Any]) -> None:
    """Require formal evidence to come from a clean, named main commit."""
    if experiment_id not in FORMAL_SEEDS:
        return
    if state.get("dirty") is not False:
        raise RuntimeError("formal E001-E003 training requires a clean Git worktree")
    if state.get("branch") != "main":
        raise RuntimeError(
            "formal E001-E003 training requires the local main branch, "
            f"got {state.get('branch')!r}"
        )
    if not state.get("commit"):
        raise RuntimeError("formal E001-E003 training requires a recorded Git commit")


def validate_formal_cuda(experiment_id: str, visible_device_count: int) -> None:
    """Reject accidental CPU, hidden-device, or multi-GPU formal runs."""
    if experiment_id not in FORMAL_SEEDS:
        return
    if int(visible_device_count) != 1:
        raise RuntimeError(
            "formal E001-E003 training requires exactly one visible CUDA GPU, "
            f"got {visible_device_count}"
        )


def validate_formal_preflight(
    experiment_id: str,
    report: dict[str, Any],
    *,
    seed: int,
    git_commit: str,
    config_sha256: str,
    protocol_sha256: str,
    pretrained_weight_sha256: str,
) -> None:
    """Bind a paid formal run to its no-GPU preflight evidence."""
    if experiment_id not in FORMAL_SEEDS:
        return
    expected = {
        "status": "pass",
        "experiment_id": experiment_id,
        "seed": int(seed),
        "config_sha256": config_sha256,
        "protocol_sha256": protocol_sha256,
        "pretrained_weight_sha256": pretrained_weight_sha256,
    }
    mismatches = {
        key: {"expected": value, "actual": report.get(key)}
        for key, value in expected.items()
        if report.get(key) != value
    }
    report_git = report.get("git")
    actual_commit = report_git.get("commit") if isinstance(report_git, dict) else None
    if actual_commit != git_commit:
        mismatches["git.commit"] = {
            "expected": git_commit,
            "actual": actual_commit,
        }
    if mismatches:
        raise RuntimeError(f"formal preflight does not match the paid run: {mismatches}")
