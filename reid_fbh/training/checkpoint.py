"""Auditable epoch-boundary checkpoints with strict resume guards."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import torch


SCHEMA_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    required = {"python", "torch_cpu", "torch_cuda"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"checkpoint RNG state missing keys: {sorted(missing)}")
    random.setstate(state["python"])
    # map_location may move every tensor in the checkpoint to CUDA, but the
    # global CPU and per-device CUDA generators both require CPU ByteTensors as
    # their serialized state inputs.
    torch.set_rng_state(state["torch_cpu"].detach().cpu())
    if torch.cuda.is_available() and state["torch_cuda"]:
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError(
                "checkpoint CUDA RNG device count does not match current environment"
            )
        torch.cuda.set_rng_state_all(
            [device_state.detach().cpu() for device_state in state["torch_cuda"]]
        )


def build_checkpoint(
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    completed_epoch: int,
    global_step: int,
    best_metric: dict[str, Any],
    config_sha256: str,
    protocol_sha256: str,
    experiment_id: str,
    git: dict[str, Any],
) -> dict[str, Any]:
    if completed_epoch < 0 or global_step < 0:
        raise ValueError("completed_epoch and global_step must be non-negative")
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "T007 epoch-boundary training checkpoint",
        "experiment_id": experiment_id,
        "completed_epoch": completed_epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "config_sha256": config_sha256,
        "protocol_sha256": protocol_sha256,
        "git": git,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": capture_rng_state(),
    }


def save_training_checkpoint(path: Path, **kwargs: Any) -> None:
    """Atomically save an epoch-boundary checkpoint.

    A mid-epoch interruption resumes from the last completed epoch; it never
    pretends partially completed optimizer steps were preserved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    torch.save(build_checkpoint(**kwargs), temporary)
    temporary.replace(path)


def read_checkpoint(path: Path, *, map_location: str | torch.device = "cpu") -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint missing: {path}")
    # T007 checkpoints are project-produced artifacts. Never use this loader for
    # an untrusted downloaded file because weights_only=False permits pickles.
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a dictionary")
    required = {
        "schema_version",
        "experiment_id",
        "completed_epoch",
        "global_step",
        "best_metric",
        "config_sha256",
        "protocol_sha256",
        "git",
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"checkpoint missing keys: {sorted(missing)}")
    if checkpoint["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported checkpoint schema {checkpoint['schema_version']}; "
            f"expected {SCHEMA_VERSION}"
        )
    return checkpoint


def validate_checkpoint_identity(
    checkpoint: dict,
    *,
    expected_config_sha256: str,
    expected_protocol_sha256: str,
    expected_experiment_id: str | None = None,
) -> None:
    mismatches = []
    if checkpoint["config_sha256"] != expected_config_sha256:
        mismatches.append("config_sha256")
    if checkpoint["protocol_sha256"] != expected_protocol_sha256:
        mismatches.append("protocol_sha256")
    if (
        expected_experiment_id is not None
        and checkpoint["experiment_id"] != expected_experiment_id
    ):
        mismatches.append("experiment_id")
    if mismatches:
        raise ValueError(f"checkpoint identity mismatch: {mismatches}")


def load_training_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    expected_config_sha256: str,
    expected_protocol_sha256: str,
    expected_experiment_id: str,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict:
    checkpoint = read_checkpoint(path, map_location=map_location)
    validate_checkpoint_identity(
        checkpoint,
        expected_config_sha256=expected_config_sha256,
        expected_protocol_sha256=expected_protocol_sha256,
        expected_experiment_id=expected_experiment_id,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    if restore_rng:
        restore_rng_state(checkpoint["rng"])
    return checkpoint


def load_model_checkpoint(
    path: Path,
    *,
    model,
    expected_config_sha256: str,
    expected_protocol_sha256: str,
    map_location: str | torch.device = "cpu",
) -> dict:
    checkpoint = read_checkpoint(path, map_location=map_location)
    validate_checkpoint_identity(
        checkpoint,
        expected_config_sha256=expected_config_sha256,
        expected_protocol_sha256=expected_protocol_sha256,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return checkpoint
