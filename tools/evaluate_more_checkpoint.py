"""Independently evaluate one frozen T007 checkpoint on dev or official test."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from reid_fbh.data import build_more_data_bundle
from reid_fbh.training.checkpoint import load_model_checkpoint
from reid_fbh.training.config import (
    config_fingerprint,
    load_baseline_config,
    validate_baseline_config,
)
from reid_fbh.training.engine import build_model, compact_metrics, evaluate_model
from reid_fbh.training.runtime import (
    atomic_write_json,
    environment_summary,
    git_state,
    protocol_fingerprint,
    sha256_file,
)


def run(args: argparse.Namespace) -> int:
    if args.split == "official" and not args.confirm_frozen_config:
        raise ValueError(
            "official test is milestone-only; pass --confirm-frozen-config after E001-E003 "
            "and checkpoint selection are frozen"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("checkpoint evaluation requires a CUDA GPU")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation report: {args.output}")
    cfg = load_baseline_config(args.config, PROJECT_ROOT)
    if args.seed is not None:
        cfg.defrost()
        cfg.SOLVER.SEED = args.seed
        cfg.freeze()
    validate_baseline_config(cfg)
    config_sha256 = config_fingerprint(cfg)
    protocol_sha256 = protocol_fingerprint(args.protocol_root)
    current_git = git_state(PROJECT_ROOT)
    if current_git["dirty"] is not False:
        raise RuntimeError("independent formal evaluation requires a clean Git worktree")

    batch_size = int(cfg.SOLVER.IMS_PER_BATCH)
    instances = int(cfg.DATALOADER.NUM_INSTANCE)
    bundle = build_more_data_bundle(
        args.data_root,
        args.protocol_root,
        identities_per_batch=batch_size // instances,
        instances_per_identity=instances,
        eval_batch_size=int(cfg.TEST.IMS_PER_BATCH),
        num_workers=int(cfg.DATALOADER.NUM_WORKERS),
        seed=int(cfg.SOLVER.SEED),
        pin_memory=True,
        image_size=tuple(cfg.INPUT.SIZE_TEST),
        pixel_mean=tuple(cfg.INPUT.PIXEL_MEAN),
        pixel_std=tuple(cfg.INPUT.PIXEL_STD),
        flip_probability=float(cfg.INPUT.PROB),
        random_erasing_probability=float(cfg.INPUT.RE_PROB),
        padding=int(cfg.INPUT.PADDING),
    )
    model = build_model(
        cfg,
        num_classes=bundle.datasets["train"].num_identities,
        project_root=PROJECT_ROOT,
        load_pretrained=False,
    )
    device = torch.device("cuda:0")
    model.to(device)
    checkpoint = load_model_checkpoint(
        args.checkpoint,
        model=model,
        expected_config_sha256=config_sha256,
        expected_protocol_sha256=protocol_sha256,
        map_location=device,
    )
    if args.split == "dev":
        query_loader = bundle.dev_query_loader
        gallery_loader = bundle.dev_gallery_loader
    else:
        query_loader = bundle.official_query_loader
        gallery_loader = bundle.official_gallery_loader
    result = evaluate_model(
        model=model,
        query_loader=query_loader,
        gallery_loader=gallery_loader,
        device=device,
    )
    result["metrics"] = compact_metrics(result["metrics"])
    report = {
        "schema_version": 1,
        "status": "pass",
        "kind": "independent frozen-checkpoint evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "official_test_milestone": args.split == "official",
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "experiment_id": checkpoint["experiment_id"],
            "completed_epoch": checkpoint["completed_epoch"],
            "best_metric_at_save": checkpoint["best_metric"],
        },
        "config_sha256": config_sha256,
        "protocol_sha256": protocol_sha256,
        "git": current_git,
        "environment": environment_summary(),
        "result": result,
        "evidence_boundary": {
            "uses_project_same_pair_evaluator": True,
            "reranking": False,
            "official_result_must_not_change_configuration": args.split == "official",
        },
    }
    atomic_write_json(args.output, report)
    metrics = result["metrics"]
    print(
        f"{args.split}: query-weighted Rank-1={metrics['query_weighted']['rank1']:.6f}, "
        f"mAP={metrics['query_weighted']['mAP']:.6f}"
    )
    print(
        f"{args.split}: pair-macro Rank-1={metrics['macro']['rank1']:.6f}, "
        f"mAP={metrics['macro']['mAP']:.6f}"
    )
    print(f"report: {args.output.resolve()}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "official"), default="dev")
    parser.add_argument("--confirm-frozen-config", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "more" / "deit_small_global_baseline.yml",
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
