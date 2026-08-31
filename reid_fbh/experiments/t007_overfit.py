"""Pure selection and acceptance helpers for the S002 overfit smoke."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any


S002_CONTRACT = {
    "experiment_id": "S002",
    "identities": 2,
    "instances_per_identity": 2,
    "steps_before_resume": 30,
    "steps_after_resume": 30,
    "loss_window": 5,
    "maximum_final_to_initial_loss_ratio": 0.5,
    "minimum_final_id_accuracy": 0.75,
    "augmentation": "deterministic evaluation transform",
    "learning_rate": "frozen T007 base LR after warmup",
}


def select_fixed_overfit_indices(
    records: Sequence,
    *,
    identities: int = 2,
    instances_per_identity: int = 2,
) -> dict[str, Any]:
    """Select the first eligible relabelled PIDs and stable image indices."""
    if identities < 2 or instances_per_identity < 2:
        raise ValueError("S002 requires at least two identities and two instances each")
    by_pid: dict[int, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_pid[int(record.pid)].append(index)
    eligible = [pid for pid in sorted(by_pid) if len(by_pid[pid]) >= instances_per_identity]
    if len(eligible) < identities:
        raise ValueError(
            f"only {len(eligible)} identities have {instances_per_identity} images"
        )
    selected_pids = eligible[:identities]
    indices = [
        index
        for pid in selected_pids
        for index in by_pid[pid][:instances_per_identity]
    ]
    return {"pids": selected_pids, "indices": indices}


def smoke_config_fingerprint(config_sha256: str) -> str:
    payload = {
        "baseline_config_sha256": config_sha256,
        "s002_contract": S002_CONTRACT,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def summarize_overfit_steps(step_reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    expected_steps = (
        S002_CONTRACT["steps_before_resume"] + S002_CONTRACT["steps_after_resume"]
    )
    if len(step_reports) != expected_steps:
        raise ValueError(f"expected {expected_steps} step reports, got {len(step_reports)}")
    window = int(S002_CONTRACT["loss_window"])
    losses = [float(report["total_loss"]) for report in step_reports]
    accuracies = [float(report["id_accuracy"]) for report in step_reports]
    finite = all(math.isfinite(value) for value in losses + accuracies)
    initial_loss = sum(losses[:window]) / window
    final_loss = sum(losses[-window:]) / window
    final_accuracy = sum(accuracies[-window:]) / window
    ratio = final_loss / initial_loss if initial_loss > 0 else math.inf
    checks = {
        "all_step_metrics_finite": finite,
        "final_loss_at_most_half_initial": (
            finite
            and ratio
            <= float(S002_CONTRACT["maximum_final_to_initial_loss_ratio"])
        ),
        "final_id_accuracy_at_least_75_percent": (
            finite
            and final_accuracy >= float(S002_CONTRACT["minimum_final_id_accuracy"])
        ),
    }
    return {
        "initial_window_mean_total_loss": initial_loss,
        "final_window_mean_total_loss": final_loss,
        "final_to_initial_loss_ratio": ratio,
        "final_window_mean_id_accuracy": final_accuracy,
        "minimum_step_loss": min(losses),
        "maximum_step_loss": max(losses),
        "checks": checks,
        "passed": all(checks.values()),
    }
