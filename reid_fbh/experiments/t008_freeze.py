"""Freeze and validate the one-shot T008 official diagnostic identity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reid_fbh.training.runtime import (
    git_state,
    protocol_fingerprint,
    sha256_file,
)


CODE_PATHS = (
    "tools/run_t008_dev_diagnostic.py",
    "tools/run_t008_official_diagnostic.py",
    "reid_fbh/data/occlusion.py",
    "reid_fbh/experiments/t008_diagnostic.py",
    "reid_fbh/experiments/t008_freeze.py",
    "reid_fbh/evaluation/more.py",
)


def resolve_project_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def build_official_identity(
    *, project_root: Path,
    spec_path: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    protocol_root = resolve_project_path(project_root, spec["protocol_root"])
    checkpoint = resolve_project_path(project_root, spec["checkpoint"])
    baseline_config = resolve_project_path(project_root, spec["baseline_config"])
    dev_summary = resolve_project_path(project_root, spec["dev_evidence"]["summary"])
    dev_per_query = resolve_project_path(project_root, spec["dev_evidence"]["per_query"])
    return {
        "schema_version": 1,
        "git": git_state(project_root),
        "experiment_id": spec["experiment_id"],
        "split": spec["split"],
        "official_config_sha256": sha256_file(spec_path),
        "baseline_config_sha256": sha256_file(baseline_config),
        "checkpoint_sha256": sha256_file(checkpoint),
        "protocol_sha256": protocol_fingerprint(protocol_root),
        "dev_summary_sha256": sha256_file(dev_summary),
        "dev_per_query_sha256": sha256_file(dev_per_query),
        "code_sha256": {
            relative: sha256_file(project_root / relative) for relative in CODE_PATHS
        },
        "output_schema_version": 1,
        "conditions": spec["occlusion"],
        "bootstrap": spec["bootstrap"],
        "expected_clean": spec["expected_clean"],
        "reference_clean_4090d": spec["reference_clean_4090d"],
        "clean_gate_amendment": spec["clean_gate_amendment"],
    }


def validate_dev_evidence(project_root: Path, spec: dict[str, Any]) -> None:
    summary_path = resolve_project_path(project_root, spec["dev_evidence"]["summary"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checks = {
        "dev_complete": summary.get("status") == "diagnostic_complete",
        "dev_split": summary.get("split") == "dev",
        "dev_not_official": summary.get("official_test_evaluated") is False,
        "dev_clean_worktree": summary.get("git", {}).get("dirty") is False,
        "dev_E001": summary.get("checkpoint", {}).get("experiment_id") == "E001",
        "all_nine_conditions": len(summary.get("conditions", {})) == 9,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"D001 dev evidence is not freeze-ready: {failed}")


def validate_official_freeze(
    *,
    project_root: Path,
    spec_path: Path,
    spec: dict[str, Any],
) -> None:
    freeze_path = resolve_project_path(project_root, spec["freeze_record"])
    if not freeze_path.is_file():
        raise FileNotFoundError(f"official freeze record missing: {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    expected = build_official_identity(
        project_root=project_root,
        spec_path=spec_path,
        spec=spec,
    )
    if expected["git"]["dirty"]:
        raise RuntimeError("official diagnostic requires a clean worktree")
    if freeze.get("status") != "ready" or freeze.get("identity") != expected:
        raise ValueError("official freeze record does not match the current run identity")
