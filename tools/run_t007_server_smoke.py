"""Run S003 on the target server: batch-64 AMP, profiling, and exact resume."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.metadata
import io
import itertools
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from reid_fbh.data import build_more_data_bundle
from reid_fbh.experiments import (
    S003_CONTRACT,
    summarize_server_timing,
    validate_pk_batch,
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
EXPECTED_PACKAGES = {
    "torch": "2.6.0+cu124",
    "torchvision": "0.21.0+cu124",
    "yacs": "0.1.8",
}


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


def model_fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        value = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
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


def nvidia_driver_version() -> str | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return output.splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def disk_summary(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {
        "path": str(Path(path).resolve()),
        "total_gib": round(usage.total / 1024**3, 2),
        "used_gib": round(usage.used / 1024**3, 2),
        "free_gib": round(usage.free / 1024**3, 2),
    }


def build_bundle(cfg, args: argparse.Namespace):
    return build_more_data_bundle(
        args.data_root,
        args.protocol_root,
        identities_per_batch=int(S003_CONTRACT["identities_per_batch"]),
        instances_per_identity=int(S003_CONTRACT["instances_per_identity"]),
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
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    triplet = create_triplet_loss(cfg, PROJECT_ROOT)
    return model, optimizer, scheduler, scaler, triplet


def run_phase(
    *,
    bundle,
    sampler_epoch: int,
    updates: int,
    model,
    optimizer,
    scaler,
    triplet,
    device,
    cfg,
    global_step: int,
) -> tuple[dict[str, Any], int]:
    bundle.train_loader.batch_sampler.set_epoch(sampler_epoch)
    if bundle.train_loader.generator is not None:
        bundle.train_loader.generator.manual_seed(int(cfg.SOLVER.SEED) + sampler_epoch)
    limited = itertools.islice(bundle.train_loader, updates)
    report, global_step = train_one_epoch(
        model=model,
        loader=limited,
        optimizer=optimizer,
        scaler=scaler,
        triplet_loss=triplet,
        device=device,
        cfg=cfg,
        epoch=sampler_epoch + 1,
        global_step=global_step,
        log_period=0,
    )
    if int(report["steps"]) != updates:
        raise RuntimeError(f"requested {updates} updates, got {report['steps']}")
    return report, global_step


def checkpoint_kwargs(
    *, model, optimizer, scheduler, scaler, global_step, identity, git
) -> dict[str, Any]:
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "completed_epoch": 0,
        "global_step": global_step,
        "best_metric": {"kind": "not_applicable_to_S003", "query_weighted_mAP": None},
        "config_sha256": identity["config_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "experiment_id": "S003",
        "git": git,
    }


def execute(args: argparse.Namespace) -> dict[str, Any]:
    wall_started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "S003",
        "task": "T007-C",
        "kind": "target-server batch-64 AMP/profile/resume smoke; not paper evidence",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "blocked",
        "contract": S003_CONTRACT,
        "evidence_boundary": {
            "paper_table_eligible": False,
            "official_test_metrics_computed": False,
            "full_dev_metrics_computed": False,
            "does_not_prove": [
                "120-epoch convergence",
                "dev or official-test retrieval performance",
                "final wall-clock cost",
                "method effectiveness",
            ],
        },
        "blockers": [],
    }
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("S003 requires a CUDA GPU")
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"S003 expects exactly one visible GPU, got {torch.cuda.device_count()}")

        packages = {
            name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES
        }
        package_checks = {
            name: packages[name] == version for name, version in EXPECTED_PACKAGES.items()
        }
        if not all(package_checks.values()):
            raise RuntimeError(
                f"package mismatch: expected {EXPECTED_PACKAGES}, got {packages}"
            )

        current_git = git_state(PROJECT_ROOT)
        if current_git["dirty"] is not False:
            raise RuntimeError("S003 requires the committed clean server-smoke code")
        if not args.weight.is_file():
            raise FileNotFoundError(f"pretrained weight missing: {args.weight}")
        weight_sha256 = sha256_file(args.weight)
        if weight_sha256 != EXPECTED_WEIGHT_SHA256:
            raise ValueError("pretrained DeiT-Small SHA256 does not match T006-A")

        cfg = load_baseline_config(args.config, PROJECT_ROOT)
        validate_baseline_config(cfg)
        if int(cfg.SOLVER.IMS_PER_BATCH) != int(S003_CONTRACT["batch_size"]):
            raise ValueError("frozen baseline config is not batch 64")
        identity = {
            "config_sha256": config_fingerprint(cfg),
            "protocol_sha256": protocol_fingerprint(args.protocol_root),
            "pretrained_weight_sha256": weight_sha256,
            "git_commit": current_git["commit"],
        }

        device = torch.device("cuda:0")
        gpu_properties = torch.cuda.get_device_properties(0)
        total_vram_gib = gpu_properties.total_memory / 1024**3
        resource_checks = {
            "single_visible_gpu": torch.cuda.device_count() == 1,
            "vram_at_least_12_gib": total_vram_gib
            >= float(S003_CONTRACT["minimum_vram_gib"]),
            "cuda_12_4_runtime": torch.version.cuda == "12.4",
            "free_disk_at_least_10_gib": shutil.disk_usage(PROJECT_ROOT).free
            >= 10 * 1024**3,
        }
        if not all(resource_checks.values()):
            raise RuntimeError(f"server resource check failed: {resource_checks}")

        seed = int(cfg.SOLVER.SEED)
        seed_everything(seed)
        bundle = build_bundle(cfg, args)
        first_batch = next(iter(bundle.train_loader))
        batch_contract = validate_pk_batch(
            first_batch["pids"].tolist(), first_batch["images"].shape
        )
        if not batch_contract["passed"]:
            raise RuntimeError(f"batch contract failed: {batch_contract['checks']}")

        model, optimizer, scheduler, scaler, triplet = build_components(
            cfg, args.weight, bundle.datasets["train"].num_identities, device
        )
        amp_scaler_enabled = scaler.is_enabled()
        if not amp_scaler_enabled:
            raise RuntimeError("S003 requires an enabled CUDA GradScaler")
        initial_model = model_fingerprint(model)
        scheduler.step(1)
        global_step = 0
        warmup, global_step = run_phase(
            bundle=bundle,
            sampler_epoch=0,
            updates=int(S003_CONTRACT["warmup_updates"]),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            triplet=triplet,
            device=device,
            cfg=cfg,
            global_step=global_step,
        )

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        phase1, global_step = run_phase(
            bundle=bundle,
            sampler_epoch=1,
            updates=int(S003_CONTRACT["updates_before_resume"]),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            triplet=triplet,
            device=device,
            cfg=cfg,
            global_step=global_step,
        )
        torch.cuda.synchronize()
        phase1_peak_allocated = torch.cuda.max_memory_allocated()
        phase1_peak_reserved = torch.cuda.max_memory_reserved()

        before_resume_model = model_fingerprint(model)
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        scheduler_state = copy.deepcopy(scheduler.state_dict())
        scaler_state = copy.deepcopy(scaler.state_dict())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        phase1_checkpoint = args.output_dir / "phase1_step013.pt"
        save_training_checkpoint(
            phase1_checkpoint,
            **checkpoint_kwargs(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                global_step=global_step,
                identity=identity,
                git=current_git,
            ),
        )
        expected_python_rng = random.random()
        expected_cpu_rng = torch.rand(4)
        expected_cuda_rng = torch.rand(4, device=device).cpu()

        del model, optimizer, scheduler, scaler, triplet
        torch.cuda.empty_cache()
        model, optimizer, scheduler, scaler, triplet = build_components(
            cfg, args.weight, bundle.datasets["train"].num_identities, device
        )
        resumed = load_training_checkpoint(
            phase1_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_config_sha256=identity["config_sha256"],
            expected_protocol_sha256=identity["protocol_sha256"],
            expected_experiment_id="S003",
            map_location=device,
        )
        resume_checks = {
            "global_step_is_13": resumed["global_step"]
            == int(S003_CONTRACT["warmup_updates"])
            + int(S003_CONTRACT["updates_before_resume"]),
            "model_exact": model_fingerprint(model) == before_resume_model,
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

        phase2, global_step = run_phase(
            bundle=bundle,
            sampler_epoch=2,
            updates=int(S003_CONTRACT["updates_after_resume"]),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            triplet=triplet,
            device=device,
            cfg=cfg,
            global_step=global_step,
        )
        torch.cuda.synchronize()
        peak_allocated = max(phase1_peak_allocated, torch.cuda.max_memory_allocated())
        peak_reserved = max(phase1_peak_reserved, torch.cuda.max_memory_reserved())
        final_model = model_fingerprint(model)
        final_checkpoint = args.output_dir / "final_step018.pt"
        save_training_checkpoint(
            final_checkpoint,
            **checkpoint_kwargs(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                global_step=global_step,
                identity=identity,
                git=current_git,
            ),
        )

        del optimizer, scheduler, scaler, triplet, model
        torch.cuda.empty_cache()
        independent = build_model(
            cfg,
            num_classes=bundle.datasets["train"].num_identities,
            project_root=PROJECT_ROOT,
            load_pretrained=False,
        ).to(device)
        loaded = load_model_checkpoint(
            final_checkpoint,
            model=independent,
            expected_config_sha256=identity["config_sha256"],
            expected_protocol_sha256=identity["protocol_sha256"],
            map_location=device,
        )
        independent_checks = {
            "experiment_id_is_S003": loaded["experiment_id"] == "S003",
            "global_step_is_18": loaded["global_step"]
            == int(S003_CONTRACT["warmup_updates"])
            + int(S003_CONTRACT["updates_before_resume"])
            + int(S003_CONTRACT["updates_after_resume"]),
            "model_exact": model_fingerprint(independent) == final_model,
        }

        finite_phase_metrics = all(
            torch.isfinite(torch.tensor(float(phase[key]))).item()
            for phase in (warmup, phase1, phase2)
            for key in ("id_loss", "triplet_loss", "total_loss", "id_accuracy")
        )
        all_checks = {
            **package_checks,
            **resource_checks,
            "amp_scaler_enabled": amp_scaler_enabled,
            **{f"batch_{key}": value for key, value in batch_contract["checks"].items()},
            "all_phase_metrics_finite": finite_phase_metrics,
            "model_changed_from_initial": final_model != initial_model,
            "peak_allocation_below_total_vram": peak_allocated
            < gpu_properties.total_memory,
            **{f"resume_{key}": value for key, value in resume_checks.items()},
            **{f"independent_{key}": value for key, value in independent_checks.items()},
        }
        timing = summarize_server_timing(
            [phase1, phase2],
            train_steps_per_epoch=len(bundle.train_loader),
            epochs=int(cfg.SOLVER.MAX_EPOCHS),
            hourly_cny=float(args.hourly_cny),
        )
        report.update(
            {
                "status": "pass" if all(all_checks.values()) else "fail",
                "identity": identity,
                "git": current_git,
                "packages": packages,
                "environment": {
                    **environment_summary(),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "cpu_count": os.cpu_count(),
                    "nvidia_driver": nvidia_driver_version(),
                    "cuda_capability": list(torch.cuda.get_device_capability(0)),
                    "project_disk": disk_summary(PROJECT_ROOT),
                },
                "resource_checks": resource_checks,
                "batch_contract": batch_contract,
                "dataset": {
                    "train_images": len(bundle.datasets["train"]),
                    "train_identities": bundle.datasets["train"].num_identities,
                    "train_steps_per_epoch": len(bundle.train_loader),
                },
                "phases": {"warmup": warmup, "before_resume": phase1, "after_resume": phase2},
                "resume_checks": resume_checks,
                "independent_load_checks": independent_checks,
                "memory": {
                    "total_vram_mib": round(gpu_properties.total_memory / 1024**2, 2),
                    "peak_allocated_mib": round(peak_allocated / 1024**2, 2),
                    "peak_reserved_mib": round(peak_reserved / 1024**2, 2),
                },
                "timing_and_cost_lower_bound": timing,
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
                "all_checks": all_checks,
            }
        )
        if report["status"] != "pass":
            report["blockers"].append("one or more pre-registered S003 checks failed")
    except Exception as error:
        report["blockers"].append(f"{type(error).__name__}: {error}")
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    wall_seconds = time.perf_counter() - wall_started
    report["s003_wall_seconds"] = wall_seconds
    report["s003_script_cost_cny"] = wall_seconds / 3600 * float(args.hourly_cny)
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
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "t007" / "S003"
    )
    parser.add_argument(
        "--report", type=Path, default=PROJECT_ROOT / "reports" / "t007_s003.json"
    )
    parser.add_argument(
        "--log", type=Path, default=PROJECT_ROOT / "logs" / "t007_s003.log"
    )
    parser.add_argument("--hourly-cny", type=float, default=1.88)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    conflicts = [path for path in (args.report, args.log) if path.exists()]
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        conflicts.append(args.output_dir)
    if conflicts:
        print(
            "S003 refuses to overwrite existing evidence: "
            + ", ".join(str(path) for path in conflicts),
            file=sys.stderr,
        )
        return 2
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w", encoding="utf-8") as log_handle:
        with contextlib.redirect_stdout(
            Tee(sys.stdout, log_handle)
        ), contextlib.redirect_stderr(Tee(sys.stderr, log_handle)):
            print("S003 T007-C target-server smoke starting")
            report = execute(args)
            atomic_write_json(args.report, report)
            print(f"status: {report['status']}")
            print(f"report: {args.report}")
            print(f"raw log: {args.log}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
