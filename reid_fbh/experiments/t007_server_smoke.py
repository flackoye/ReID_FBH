"""Pure contracts and summaries for the T007-C/S003 server smoke."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any


S003_CONTRACT = {
    "experiment_id": "S003",
    "batch_size": 64,
    "identities_per_batch": 16,
    "instances_per_identity": 4,
    "warmup_updates": 3,
    "updates_before_resume": 10,
    "updates_after_resume": 5,
    "minimum_vram_gib": 12,
    "amp_required": True,
    "hourly_cny_default": 1.88,
    "formal_seed_count": 3,
}


def validate_pk_batch(pids: Sequence[int], image_shape: Sequence[int]) -> dict[str, Any]:
    """Validate that a real server batch is the frozen 16P4K contract."""
    counts = Counter(int(pid) for pid in pids)
    expected_batch = int(S003_CONTRACT["batch_size"])
    expected_p = int(S003_CONTRACT["identities_per_batch"])
    expected_k = int(S003_CONTRACT["instances_per_identity"])
    checks = {
        "image_shape_is_64x3x256x128": list(image_shape) == [64, 3, 256, 128],
        "has_16_identities": len(counts) == expected_p,
        "has_4_instances_per_identity": (
            len(pids) == expected_batch
            and sorted(counts.values()) == [expected_k] * expected_p
        ),
    }
    return {
        "shape": list(image_shape),
        "identity_count": len(counts),
        "pid_counts": {str(pid): count for pid, count in sorted(counts.items())},
        "checks": checks,
        "passed": all(checks.values()),
    }


def summarize_server_timing(
    phase_reports: Sequence[dict[str, Any]],
    *,
    train_steps_per_epoch: int,
    epochs: int,
    hourly_cny: float,
) -> dict[str, Any]:
    """Estimate a training-only lower bound from measured server updates."""
    if not phase_reports:
        raise ValueError("at least one measured phase report is required")
    steps = sum(int(report["steps"]) for report in phase_reports)
    images = sum(int(report["images"]) for report in phase_reports)
    seconds = sum(float(report["seconds"]) for report in phase_reports)
    if steps <= 0 or images <= 0 or seconds <= 0:
        raise ValueError("measured timing values must be positive")
    seconds_per_step = seconds / steps
    images_per_second = images / seconds
    epoch_seconds = seconds_per_step * int(train_steps_per_epoch)
    training_hours = epoch_seconds * int(epochs) / 3600
    formal_seed_count = int(S003_CONTRACT["formal_seed_count"])
    values = [seconds_per_step, images_per_second, epoch_seconds, training_hours]
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("timing estimate contains a non-finite value")
    return {
        "measured_steps": steps,
        "measured_images": images,
        "measured_seconds": seconds,
        "seconds_per_optimizer_update": seconds_per_step,
        "images_per_second": images_per_second,
        "train_steps_per_epoch": int(train_steps_per_epoch),
        "estimated_training_seconds_per_epoch": epoch_seconds,
        "epochs": int(epochs),
        "estimated_training_only_hours": training_hours,
        "hourly_cny": float(hourly_cny),
        "estimated_training_only_cny": training_hours * float(hourly_cny),
        "formal_seed_count": formal_seed_count,
        "estimated_three_seed_training_only_hours": training_hours * formal_seed_count,
        "estimated_three_seed_training_only_cny": (
            training_hours * formal_seed_count * float(hourly_cny)
        ),
        "boundary": (
            "lower-bound estimate from short S003 updates; excludes model startup, "
            "full-dev evaluation, checkpoint I/O, upload, queueing, and failures"
        ),
    }
