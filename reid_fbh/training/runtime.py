"""Reproducibility, hashing, and environment helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_fingerprint(protocol_root: Path) -> str:
    """Hash the frozen text protocol independent of Git checkout line endings."""
    protocol_root = Path(protocol_root).resolve()
    if not protocol_root.is_dir():
        raise FileNotFoundError(f"protocol root missing: {protocol_root}")
    files = sorted(path for path in protocol_root.rglob("*") if path.is_file())
    if len(files) != 30:
        raise ValueError(f"expected 30 protocol manifests, found {len(files)}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(protocol_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    metadata_path = protocol_root.parent / f"{protocol_root.name}.json"
    if metadata_path.is_file():
        metadata_name = f"../{metadata_path.name}".encode("utf-8")
        digest.update(len(metadata_name).to_bytes(4, "big"))
        digest.update(metadata_name)
        digest.update(metadata_path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def git_state(project_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        status = run("status", "--porcelain")
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("branch", "--show-current"),
            "dirty": bool(status),
            "dirty_entries": len(status.splitlines()) if status else 0,
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "branch": None, "dirty": None, "dirty_entries": None}


def environment_summary() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "compiled_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_vram_mib": (
            round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 2)
            if torch.cuda.is_available()
            else None
        ),
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
