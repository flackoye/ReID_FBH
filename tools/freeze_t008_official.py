"""Create the immutable run-identity record required by T008-D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from reid_fbh.experiments.t008_freeze import (
    build_official_identity,
    resolve_project_path,
    validate_dev_evidence,
)
from reid_fbh.training.runtime import atomic_write_json
from tools.run_t008_dev_diagnostic import validate_contract


def run(spec_path: Path) -> int:
    spec_path = spec_path.resolve()
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise TypeError("official configuration must be a mapping")
    validate_contract(spec)
    if spec["split"] != "official":
        raise ValueError("freeze tool only accepts the official T008 configuration")
    validate_dev_evidence(PROJECT_ROOT, spec)
    identity = build_official_identity(
        project_root=PROJECT_ROOT,
        spec_path=spec_path,
        spec=spec,
    )
    if identity["git"]["dirty"]:
        raise RuntimeError("freeze requires a clean worktree")
    output = resolve_project_path(PROJECT_ROOT, spec["freeze_record"])
    if output.exists():
        raise FileExistsError(f"refusing to overwrite official freeze: {output}")
    atomic_write_json(output, {"schema_version": 1, "status": "ready", "identity": identity})
    print("T008-D official freeze ready")
    print(f"commit: {identity['git']['commit']}")
    print(f"record: {output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "more" / "t008_official_occlusion.yml",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args().config))
