"""Run the no-GPU preflight for one frozen T007 formal experiment."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torchvision

from reid_fbh.data import build_more_data_bundle
from reid_fbh.experiments.t007_formal import FORMAL_SEEDS, validate_formal_git
from reid_fbh.training.config import (
    config_fingerprint,
    config_summary,
    load_baseline_config,
    validate_baseline_config,
)
from reid_fbh.training.runtime import (
    atomic_write_json,
    git_state,
    protocol_fingerprint,
    sha256_file,
)


EXPECTED_WEIGHT_SHA256 = (
    "649709d94f9fd790ea86c16f99d788e709b86a1f64315a19d887895f9948fb09"
)
MINIMUM_FREE_DISK_GIB = 15.0


def resolved_config(experiment_id: str, config_path: Path):
    cfg = load_baseline_config(config_path, PROJECT_ROOT)
    cfg.defrost()
    cfg.SOLVER.SEED = FORMAL_SEEDS[experiment_id]
    cfg.freeze()
    validate_baseline_config(cfg)
    return cfg


def run(args: argparse.Namespace) -> int:
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (PROJECT_ROOT / "outputs" / "t007" / args.experiment_id).resolve()
    )
    report_path = output_dir / "preflight.json"
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite formal preflight: {report_path}")
    if any(
        (output_dir / name).exists()
        for name in ("run_identity.json", "events.jsonl", "last.pt", "failure.json")
    ):
        raise FileExistsError(
            f"formal output already contains run evidence; use the explicit resume flow: {output_dir}"
        )

    git = git_state(PROJECT_ROOT)
    validate_formal_git(args.experiment_id, git)
    cfg = resolved_config(args.experiment_id, args.config)

    if not args.weight.is_file():
        raise FileNotFoundError(f"pretrained weight missing: {args.weight}")
    weight_sha256 = sha256_file(args.weight)
    if weight_sha256 != EXPECTED_WEIGHT_SHA256:
        raise ValueError("pretrained DeiT-Small SHA256 does not match T006-A")

    protocol_sha256 = protocol_fingerprint(args.protocol_root)
    batch_size = int(cfg.SOLVER.IMS_PER_BATCH)
    instances = int(cfg.DATALOADER.NUM_INSTANCE)
    bundle = build_more_data_bundle(
        args.data_root,
        args.protocol_root,
        identities_per_batch=batch_size // instances,
        instances_per_identity=instances,
        eval_batch_size=int(cfg.TEST.IMS_PER_BATCH),
        num_workers=0,
        seed=int(cfg.SOLVER.SEED),
        pin_memory=False,
        image_size=tuple(cfg.INPUT.SIZE_TRAIN),
        pixel_mean=tuple(cfg.INPUT.PIXEL_MEAN),
        pixel_std=tuple(cfg.INPUT.PIXEL_STD),
        flip_probability=float(cfg.INPUT.PROB),
        random_erasing_probability=float(cfg.INPUT.RE_PROB),
        padding=int(cfg.INPUT.PADDING),
    )
    free_disk_gib = shutil.disk_usage(PROJECT_ROOT).free / 1024**3
    if free_disk_gib < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError(
            f"formal run requires at least {MINIMUM_FREE_DISK_GIB:.0f} GiB free, "
            f"got {free_disk_gib:.2f} GiB"
        )

    report = {
        "schema_version": 1,
        "status": "pass",
        "kind": "T007 formal no-GPU preflight; not training or paper evidence",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": args.experiment_id,
        "seed": int(cfg.SOLVER.SEED),
        "git": git,
        "config_sha256": config_fingerprint(cfg),
        "protocol_sha256": protocol_sha256,
        "pretrained_weight_sha256": weight_sha256,
        "configuration": config_summary(cfg),
        "packages": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "yacs": package_version("yacs"),
        },
        "dataset": {
            "train_images": len(bundle.datasets["train"]),
            "train_identities": bundle.datasets["train"].num_identities,
            "dev_query_images": len(bundle.datasets["dev_query"]),
            "dev_gallery_images": len(bundle.datasets["dev_gallery"]),
        },
        "resources": {
            "free_disk_gib": round(free_disk_gib, 2),
            "minimum_free_disk_gib": MINIMUM_FREE_DISK_GIB,
            "gpu_required_for_this_preflight": False,
        },
        "next_command_must_use_same_commit": git["commit"],
        "evidence_boundary": {
            "training_started": False,
            "dev_metrics_computed": False,
            "official_test_metrics_computed": False,
            "paper_table_eligible": False,
        },
    }
    atomic_write_json(report_path, report)
    print(f"{args.experiment_id} formal no-GPU preflight passed")
    print(f"commit: {git['commit']}")
    print(f"seed: {cfg.SOLVER.SEED}")
    print(f"free disk GiB: {free_disk_gib:.2f}")
    print(f"report: {report_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", choices=tuple(FORMAL_SEEDS), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "more" / "deit_small_global_baseline.yml",
    )
    parser.add_argument(
        "--weight",
        type=Path,
        default=PROJECT_ROOT
        / "weights"
        / "deit_small_distilled_patch16_224-649709d9.pth",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "MoRe" / "MoRe - Final Version",
    )
    parser.add_argument(
        "--protocol-root",
        type=Path,
        default=PROJECT_ROOT / "protocols" / "more" / "MORE-A2B-PERPAIR-v2",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
