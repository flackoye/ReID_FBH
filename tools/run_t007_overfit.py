"""Run S002: fixed-real-batch overfit plus simulated checkpoint restart."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from reid_fbh.data import MoreDataset, collate_more, make_more_transform
from reid_fbh.experiments import (
    S002_CONTRACT,
    select_fixed_overfit_indices,
    smoke_config_fingerprint,
    summarize_overfit_steps,
)
from reid_fbh.training.checkpoint import (
    load_model_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from reid_fbh.training.config import (
    config_fingerprint,
    load_baseline_config,
    validate_baseline_config,
)
from reid_fbh.training.engine import (
    build_model,
    create_optimizer,
    create_scheduler,
    create_triplet_loss,
    train_one_epoch,
)
from reid_fbh.training.runtime import (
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


class Tee(io.TextIOBase):
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def manifest_paths(protocol_root: Path) -> list[Path]:
    return [protocol_root / f"pair{pair:02d}" / "train.txt" for pair in range(1, 7)]


def model_fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


def states_equal(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return left.device.type == right.device.type and torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            states_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            states_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def build_components(cfg, weight: Path, num_classes: int, device: torch.device):
    model_cfg = cfg.clone()
    model_cfg.defrost()
    model_cfg.MODEL.PRETRAIN_PATH = str(weight.resolve())
    model_cfg.freeze()
    model = build_model(
        model_cfg,
        num_classes=num_classes,
        project_root=PROJECT_ROOT,
        load_pretrained=True,
    ).to(device)
    optimizer = create_optimizer(cfg, model)
    scheduler = create_scheduler(cfg, optimizer, PROJECT_ROOT)
    # S002 holds the formal base LR constant. It is an overfit diagnostic, not
    # a shortened claim about the 120-epoch cosine schedule.
    scheduler.step(int(cfg.SOLVER.WARMUP_EPOCHS))
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    triplet = create_triplet_loss(cfg, PROJECT_ROOT)
    return model, optimizer, scheduler, scaler, triplet


def run_steps(
    *, count: int, model, optimizer, scaler, triplet, batch, device, cfg, global_step
):
    reports = []
    for _ in range(count):
        report, global_step = train_one_epoch(
            model=model,
            loader=[batch],
            optimizer=optimizer,
            scaler=scaler,
            triplet_loss=triplet,
            device=device,
            cfg=cfg,
            epoch=1,
            global_step=global_step,
            log_period=0,
        )
        reports.append(report)
        print(
            f"step {global_step:02d}: loss={report['total_loss']:.6f}, "
            f"id_acc={report['id_accuracy']:.2f}"
        )
    return reports, global_step


def checkpoint_arguments(
    *, model, optimizer, scheduler, scaler, completed_epoch, global_step, identity, git
):
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "completed_epoch": completed_epoch,
        "global_step": global_step,
        "best_metric": {
            "kind": "not_applicable_to_S002",
            "query_weighted_mAP": None,
        },
        "config_sha256": identity["smoke_config_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "experiment_id": "S002",
        "git": git,
    }


def execute(args: argparse.Namespace) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "S002",
        "task": "T007-B",
        "kind": "fixed-real-batch overfit and resume smoke; not paper evidence",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "blocked",
        "contract": S002_CONTRACT,
        "evidence_boundary": {
            "paper_table_eligible": False,
            "official_test_metrics_computed": False,
            "does_not_prove": [
                "full training convergence",
                "dev or official-test retrieval performance",
                "server batch-64 viability",
                "method effectiveness",
            ],
        },
        "blockers": [],
    }
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("S002 requires cuda:0")
        if not args.weight.is_file():
            raise FileNotFoundError(f"pretrained weight missing: {args.weight}")
        weight_sha256 = sha256_file(args.weight)
        if weight_sha256 != EXPECTED_WEIGHT_SHA256:
            raise ValueError("pretrained weight SHA256 does not match T006-A")

        cfg = load_baseline_config(args.config, PROJECT_ROOT)
        validate_baseline_config(cfg)
        baseline_sha256 = config_fingerprint(cfg)
        identity = {
            "baseline_config_sha256": baseline_sha256,
            "smoke_config_sha256": smoke_config_fingerprint(baseline_sha256),
            "protocol_sha256": protocol_fingerprint(args.protocol_root),
            "pretrained_weight_sha256": weight_sha256,
        }
        git = git_state(PROJECT_ROOT)
        seed = int(cfg.SOLVER.SEED)
        seed_everything(seed)
        device = torch.device("cuda:0")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        transform = make_more_transform(
            train=False,
            image_size=tuple(cfg.INPUT.SIZE_TRAIN),
            pixel_mean=tuple(cfg.INPUT.PIXEL_MEAN),
            pixel_std=tuple(cfg.INPUT.PIXEL_STD),
        )
        dataset = MoreDataset(
            args.data_root,
            manifest_paths(args.protocol_root),
            transform,
            relabel=True,
        )
        selection = select_fixed_overfit_indices(dataset.records)
        batch = collate_more([dataset[index] for index in selection["indices"]])
        pid_counts = {
            str(pid): batch["pids"].tolist().count(pid)
            for pid in sorted(set(batch["pids"].tolist()))
        }
        if sorted(pid_counts.values()) != [2, 2]:
            raise RuntimeError(f"fixed batch is not 2P2K: {pid_counts}")

        model, optimizer, scheduler, scaler, triplet = build_components(
            cfg, args.weight, dataset.num_identities, device
        )
        initial_model_sha256 = model_fingerprint(model)
        initial_patch = model.base.patch_embed.proj.weight.detach().clone()
        initial_classifier = model.classifier.weight.detach().clone()
        before_reports, global_step = run_steps(
            count=int(S002_CONTRACT["steps_before_resume"]),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            triplet=triplet,
            batch=batch,
            device=device,
            cfg=cfg,
            global_step=0,
        )
        before_resume_model_sha256 = model_fingerprint(model)
        optimizer_state = optimizer.state_dict()
        scheduler_state = scheduler.state_dict()
        scaler_state = scaler.state_dict()

        args.output_dir.mkdir(parents=True, exist_ok=True)
        phase1_checkpoint = args.output_dir / "phase1_step030.pt"
        save_training_checkpoint(
            phase1_checkpoint,
            **checkpoint_arguments(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                completed_epoch=1,
                global_step=global_step,
                identity=identity,
                git=git,
            ),
        )
        expected_python_rng = random.random()
        expected_cpu_rng = torch.rand(4)
        expected_cuda_rng = torch.rand(4, device=device).cpu()

        del model, optimizer, scheduler, scaler, triplet
        torch.cuda.empty_cache()
        model, optimizer, scheduler, scaler, triplet = build_components(
            cfg, args.weight, dataset.num_identities, device
        )
        resumed = load_training_checkpoint(
            phase1_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_config_sha256=identity["smoke_config_sha256"],
            expected_protocol_sha256=identity["protocol_sha256"],
            expected_experiment_id="S002",
            map_location=device,
        )
        resume_checks = {
            "global_step_is_30": resumed["global_step"]
            == int(S002_CONTRACT["steps_before_resume"]),
            "model_exact": model_fingerprint(model) == before_resume_model_sha256,
            "optimizer_exact": states_equal(optimizer.state_dict(), optimizer_state),
            "scheduler_exact": states_equal(scheduler.state_dict(), scheduler_state),
            "scaler_exact": states_equal(scaler.state_dict(), scaler_state),
            "python_rng_exact": random.random() == expected_python_rng,
            "cpu_rng_exact": torch.equal(torch.rand(4), expected_cpu_rng),
            "cuda_rng_exact": torch.equal(
                torch.rand(4, device=device).cpu(), expected_cuda_rng
            ),
        }
        if not all(resume_checks.values()):
            raise RuntimeError(f"resume check failed: {resume_checks}")

        after_reports, global_step = run_steps(
            count=int(S002_CONTRACT["steps_after_resume"]),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            triplet=triplet,
            batch=batch,
            device=device,
            cfg=cfg,
            global_step=global_step,
        )
        final_model_sha256 = model_fingerprint(model)
        parameter_checks = {
            "model_changed_from_initial": final_model_sha256 != initial_model_sha256,
            "patch_embedding_changed": not torch.equal(
                initial_patch, model.base.patch_embed.proj.weight.detach()
            ),
            "classifier_changed": not torch.equal(
                initial_classifier, model.classifier.weight.detach()
            ),
        }
        final_checkpoint = args.output_dir / "final_step060.pt"
        save_training_checkpoint(
            final_checkpoint,
            **checkpoint_arguments(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                completed_epoch=2,
                global_step=global_step,
                identity=identity,
                git=git,
            ),
        )

        del optimizer, scheduler, scaler, triplet
        independent = build_model(
            cfg,
            num_classes=dataset.num_identities,
            project_root=PROJECT_ROOT,
            load_pretrained=False,
        ).to(device)
        loaded = load_model_checkpoint(
            final_checkpoint,
            model=independent,
            expected_config_sha256=identity["smoke_config_sha256"],
            expected_protocol_sha256=identity["protocol_sha256"],
            map_location=device,
        )
        independent_checks = {
            "experiment_id_is_S002": loaded["experiment_id"] == "S002",
            "global_step_is_60": loaded["global_step"]
            == int(S002_CONTRACT["steps_before_resume"])
            + int(S002_CONTRACT["steps_after_resume"]),
            "model_exact": model_fingerprint(independent) == final_model_sha256,
        }

        overfit = summarize_overfit_steps(before_reports + after_reports)
        all_checks = {
            **overfit["checks"],
            **{f"resume_{key}": value for key, value in resume_checks.items()},
            **parameter_checks,
            **{f"independent_{key}": value for key, value in independent_checks.items()},
        }
        report.update(
            {
                "status": "pass" if all(all_checks.values()) else "fail",
                "identity": identity,
                "git": git,
                "environment": environment_summary(),
                "fixed_batch": {
                    "shape": list(batch["images"].shape),
                    "relabeled_pid_counts": pid_counts,
                    "original_pids": batch["original_pids"].tolist(),
                    "relative_paths": list(batch["relative_paths"]),
                    "augmentation": "none; deterministic evaluation transform",
                },
                "optimization": {
                    "optimizer": cfg.SOLVER.OPTIMIZER_NAME,
                    "learning_rates": sorted(
                        {float(group["lr"]) for group in optimizer_state["param_groups"]}
                    ),
                    "id_loss_weight": float(cfg.MODEL.ID_LOSS_WEIGHT),
                    "triplet_loss_weight": float(cfg.MODEL.TRIPLET_LOSS_WEIGHT),
                    "triplet": "soft-margin",
                    "amp": True,
                },
                "overfit": overfit,
                "resume_checks": resume_checks,
                "parameter_checks": parameter_checks,
                "independent_load_checks": independent_checks,
                "all_checks": all_checks,
                "checkpoints": {
                    "phase1": {
                        "path": str(phase1_checkpoint.resolve()),
                        "sha256": sha256_file(phase1_checkpoint),
                    },
                    "final": {
                        "path": str(final_checkpoint.resolve()),
                        "sha256": sha256_file(final_checkpoint),
                    },
                },
                "cuda_peak_allocated_mib": round(
                    torch.cuda.max_memory_allocated() / 1024**2, 2
                ),
            }
        )
        if report["status"] != "pass":
            report["blockers"].append("one or more pre-registered S002 checks failed")
    except Exception as error:
        report["blockers"].append(f"{type(error).__name__}: {error}")
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "t007" / "S002",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "t007_s002.json",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=PROJECT_ROOT / "logs" / "t007_s002.log",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.report = args.report.resolve()
    args.log = args.log.resolve()
    conflicts = [path for path in (args.report, args.log) if path.exists()]
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        conflicts.append(args.output_dir)
    if conflicts:
        print(
            "S002 refuses to overwrite existing evidence: "
            + ", ".join(str(path) for path in conflicts),
            file=sys.stderr,
        )
        return 2
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w", encoding="utf-8") as log_handle:
        with contextlib.redirect_stdout(Tee(sys.stdout, log_handle)), contextlib.redirect_stderr(
            Tee(sys.stderr, log_handle)
        ):
            print("S002 T007-B fixed-batch overfit starting")
            report = execute(args)
            atomic_write_json(args.report, report)
            print(f"status: {report['status']}")
            print(f"report: {args.report}")
            print(f"raw log: {args.log}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
