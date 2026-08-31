"""Train the frozen T007 DeiT-Small global baseline with exact epoch resume."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from reid_fbh.data import build_more_data_bundle
from reid_fbh.experiments.t007_formal import (
    FORMAL_SEEDS,
    validate_formal_cuda,
    validate_formal_git,
    validate_formal_preflight,
)
from reid_fbh.training.checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from reid_fbh.training.config import (
    config_fingerprint,
    config_summary,
    load_baseline_config,
    validate_baseline_config,
)
from reid_fbh.training.engine import (
    build_model,
    compact_metrics,
    create_optimizer,
    create_scheduler,
    create_triplet_loss,
    evaluate_model,
    train_one_epoch,
)
from reid_fbh.training.runtime import (
    append_jsonl,
    atomic_write_json,
    environment_summary,
    git_state,
    protocol_fingerprint,
    seed_everything,
    sha256_file,
)


EXPECTED_WEIGHT_SHA256 = (
    "649709d94f9fd790ea86c16f99d788e709b86a1f64315a19d887895f9948fb09"
)
def resolved_config(args: argparse.Namespace):
    cfg = load_baseline_config(args.config, PROJECT_ROOT)
    if args.seed is not None:
        cfg.defrost()
        cfg.SOLVER.SEED = int(args.seed)
        cfg.freeze()
    validate_baseline_config(cfg)
    expected_seed = FORMAL_SEEDS.get(args.experiment_id)
    if expected_seed is not None and int(cfg.SOLVER.SEED) != expected_seed:
        raise ValueError(
            f"{args.experiment_id} is pre-registered with seed {expected_seed}, "
            f"got {cfg.SOLVER.SEED}"
        )
    return cfg


def make_data(cfg, args: argparse.Namespace):
    batch_size = int(cfg.SOLVER.IMS_PER_BATCH)
    instances = int(cfg.DATALOADER.NUM_INSTANCE)
    return build_more_data_bundle(
        args.data_root,
        args.protocol_root,
        identities_per_batch=batch_size // instances,
        instances_per_identity=instances,
        eval_batch_size=int(cfg.TEST.IMS_PER_BATCH),
        num_workers=int(cfg.DATALOADER.NUM_WORKERS),
        seed=int(cfg.SOLVER.SEED),
        pin_memory=True,
        image_size=tuple(cfg.INPUT.SIZE_TRAIN),
        pixel_mean=tuple(cfg.INPUT.PIXEL_MEAN),
        pixel_std=tuple(cfg.INPUT.PIXEL_STD),
        flip_probability=float(cfg.INPUT.PROB),
        random_erasing_probability=float(cfg.INPUT.RE_PROB),
        padding=int(cfg.INPUT.PADDING),
    )


def checkpoint_kwargs(
    *, model, optimizer, scheduler, scaler, epoch, global_step, best, identity, git
):
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "completed_epoch": epoch,
        "global_step": global_step,
        "best_metric": best,
        "config_sha256": identity["config_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "experiment_id": identity["experiment_id"],
        "git": git,
    }


def run(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("T007 baseline training requires a CUDA GPU")
    validate_formal_cuda(args.experiment_id, torch.cuda.device_count())
    cfg = resolved_config(args)
    seed = int(cfg.SOLVER.SEED)
    config_sha256 = config_fingerprint(cfg)
    protocol_sha256 = protocol_fingerprint(args.protocol_root)
    current_git = git_state(PROJECT_ROOT)
    validate_formal_git(args.experiment_id, current_git)
    if not args.weight.is_file():
        raise FileNotFoundError(f"pretrained weight missing: {args.weight}")
    weight_sha256 = sha256_file(args.weight)
    if weight_sha256 != EXPECTED_WEIGHT_SHA256:
        raise ValueError("pretrained DeiT-Small SHA256 does not match T006-A")

    output_dir = args.output_dir.resolve()
    if args.experiment_id in FORMAL_SEEDS:
        preflight_path = output_dir / "preflight.json"
        if not preflight_path.is_file():
            raise FileNotFoundError(
                f"formal training requires its no-GPU preflight: {preflight_path}"
            )
        validate_formal_preflight(
            args.experiment_id,
            json.loads(preflight_path.read_text(encoding="utf-8")),
            seed=seed,
            git_commit=current_git["commit"],
            config_sha256=config_sha256,
            protocol_sha256=protocol_sha256,
            pretrained_weight_sha256=weight_sha256,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "events.jsonl"
    identity_path = output_dir / "run_identity.json"
    snapshot_path = output_dir / "resolved_config.yml"
    last_checkpoint = output_dir / "last.pt"
    identity = {
        "schema_version": 1,
        "experiment_id": args.experiment_id,
        "seed": seed,
        "config_sha256": config_sha256,
        "protocol_sha256": protocol_sha256,
        "pretrained_weight_sha256": weight_sha256,
        "git_commit": current_git["commit"],
    }
    if identity_path.exists():
        recorded = json.loads(identity_path.read_text(encoding="utf-8"))
        if recorded != identity:
            raise ValueError("existing output directory has a different run identity")
    else:
        atomic_write_json(identity_path, identity)
    config_text = cfg.dump(sort_keys=True)
    if snapshot_path.exists() and snapshot_path.read_text(encoding="utf-8") != config_text:
        raise ValueError("resolved config snapshot would be overwritten by different content")
    if not snapshot_path.exists():
        snapshot_path.write_text(config_text, encoding="utf-8")
    if last_checkpoint.exists() and args.resume is None:
        raise FileExistsError(
            f"{last_checkpoint} already exists; pass --resume explicitly to continue"
        )

    seed_everything(seed)
    bundle = make_data(cfg, args)
    num_classes = bundle.datasets["train"].num_identities
    model_cfg = cfg.clone()
    model_cfg.defrost()
    model_cfg.MODEL.PRETRAIN_PATH = str(args.weight.resolve())
    model_cfg.freeze()
    model = build_model(
        model_cfg, num_classes=num_classes, project_root=PROJECT_ROOT, load_pretrained=True
    )
    device = torch.device("cuda:0")
    model.to(device)
    optimizer = create_optimizer(cfg, model)
    scheduler = create_scheduler(cfg, optimizer, PROJECT_ROOT)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    triplet_loss = create_triplet_loss(cfg, PROJECT_ROOT)

    global_step = 0
    start_epoch = 1
    best = {"epoch": None, "query_weighted_mAP": None}
    if args.resume is not None:
        checkpoint = load_training_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_config_sha256=config_sha256,
            expected_protocol_sha256=protocol_sha256,
            expected_experiment_id=args.experiment_id,
            map_location=device,
        )
        if args.experiment_id in FORMAL_SEEDS:
            checkpoint_git = checkpoint.get("git", {})
            if (
                checkpoint_git.get("commit") != current_git.get("commit")
                or checkpoint_git.get("dirty") is not False
            ):
                raise ValueError(
                    "formal resume requires the same clean Git commit recorded by checkpoint"
                )
        start_epoch = int(checkpoint["completed_epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best = checkpoint["best_metric"]
        append_jsonl(
            log_path,
            {
                "event": "resume",
                "from": str(args.resume.resolve()),
                "start_epoch": start_epoch,
                "global_step": global_step,
            },
        )
    else:
        epoch0 = evaluate_model(
            model=model,
            query_loader=bundle.dev_query_loader,
            gallery_loader=bundle.dev_gallery_loader,
            device=device,
        )
        epoch0["metrics"] = compact_metrics(epoch0["metrics"])
        best = {
            "epoch": 0,
            "query_weighted_mAP": epoch0["metrics"]["query_weighted"]["mAP"],
        }
        append_jsonl(log_path, {"event": "dev", "epoch": 0, "result": epoch0})
        initial_kwargs = checkpoint_kwargs(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=0,
            global_step=0,
            best=best,
            identity=identity,
            git=current_git,
        )
        save_training_checkpoint(output_dir / "epoch_000.pt", **initial_kwargs)
        save_training_checkpoint(last_checkpoint, **initial_kwargs)
        save_training_checkpoint(output_dir / "best.pt", **initial_kwargs)

    maximum = int(cfg.SOLVER.MAX_EPOCHS)
    stop_after = args.stop_after_epoch if args.stop_after_epoch is not None else maximum
    if not start_epoch <= stop_after <= maximum:
        raise ValueError(
            f"stop epoch must be in [{start_epoch}, {maximum}], got {stop_after}"
        )
    append_jsonl(
        log_path,
        {
            "event": "start",
            "at_utc": datetime.now(timezone.utc).isoformat(),
            "start_epoch": start_epoch,
            "stop_after_epoch": stop_after,
            "identity": identity,
            "git": current_git,
            "environment": environment_summary(),
            "configuration": config_summary(cfg),
        },
    )

    for epoch in range(start_epoch, stop_after + 1):
        scheduler.step(epoch)
        bundle.train_loader.batch_sampler.set_epoch(epoch - 1)
        if bundle.train_loader.generator is not None:
            bundle.train_loader.generator.manual_seed(seed + epoch)
        train_report, global_step = train_one_epoch(
            model=model,
            loader=bundle.train_loader,
            optimizer=optimizer,
            scaler=scaler,
            triplet_loss=triplet_loss,
            device=device,
            cfg=cfg,
            epoch=epoch,
            global_step=global_step,
            log_period=int(cfg.SOLVER.LOG_PERIOD),
        )
        append_jsonl(log_path, {"event": "train_epoch", "result": train_report})

        dev_report = None
        should_evaluate = (
            epoch % int(cfg.SOLVER.EVAL_PERIOD) == 0 or epoch == maximum
        )
        improved = False
        if should_evaluate:
            dev_report = evaluate_model(
                model=model,
                query_loader=bundle.dev_query_loader,
                gallery_loader=bundle.dev_gallery_loader,
                device=device,
            )
            dev_report["metrics"] = compact_metrics(dev_report["metrics"])
            current_map = dev_report["metrics"]["query_weighted"]["mAP"]
            improved = current_map > float(best["query_weighted_mAP"])
            if improved:
                best = {"epoch": epoch, "query_weighted_mAP": current_map}
            append_jsonl(
                log_path, {"event": "dev", "epoch": epoch, "result": dev_report}
            )

        save_kwargs = checkpoint_kwargs(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best=best,
            identity=identity,
            git=current_git,
        )
        save_training_checkpoint(last_checkpoint, **save_kwargs)
        if epoch % int(cfg.SOLVER.CHECKPOINT_PERIOD) == 0 or epoch == maximum:
            save_training_checkpoint(output_dir / f"epoch_{epoch:03d}.pt", **save_kwargs)
        if improved:
            save_training_checkpoint(output_dir / "best.pt", **save_kwargs)

        summary = {
            "status": "running" if epoch < maximum else "training_complete",
            "experiment_id": args.experiment_id,
            "completed_epoch": epoch,
            "global_step": global_step,
            "best_metric": best,
            "latest_train": train_report,
            "latest_dev": dev_report,
            "identity": identity,
            "cuda_peak_allocated_mib": round(
                torch.cuda.max_memory_allocated() / 1024**2, 2
            ),
            "evidence_boundary": {
                "official_test_evaluated": False,
                "paper_result_requires_independent_frozen_checkpoint_evaluation": True,
            },
        }
        atomic_write_json(output_dir / "summary.json", summary)
        print(
            f"epoch {epoch}/{maximum}: loss={train_report['total_loss']:.6f}, "
            f"best dev mAP={best['query_weighted_mAP']:.6f} at epoch {best['epoch']}"
        )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-epoch", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except Exception:
        failure_path = args.output_dir.resolve() / "failure.json"
        atomic_write_json(
            failure_path,
            {
                "status": "invalid",
                "experiment_id": args.experiment_id,
                "at_utc": datetime.now(timezone.utc).isoformat(),
                "traceback": traceback.format_exc(),
            },
        )
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
