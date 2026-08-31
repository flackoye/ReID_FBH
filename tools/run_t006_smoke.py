"""Run S001: one real MoRe train step plus a tiny six-pair dev evaluation.

This command is an engineering smoke/profiling check. Its dev metrics are
deliberately computed from a tiny subset after one optimizer step and are not
valid baseline or paper results.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = PROJECT_ROOT / "third_party" / "TransReID"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(VENDOR_ROOT))

from config import cfg as upstream_cfg  # type: ignore[import-not-found]
from loss.triplet_loss import TripletLoss  # type: ignore[import-not-found]
from model import make_model  # type: ignore[import-not-found]

from reid_fbh.data import build_more_data_bundle, collate_more
from reid_fbh.evaluation import evaluate_more
from reid_fbh.experiments import select_dev_smoke_indices, validate_t006_smoke_config

EXPECTED_WEIGHT_SHA256 = (
    "649709d94f9fd790ea86c16f99d788e709b86a1f64315a19d887895f9948fb09"
)
WEIGHT_SENTINELS = (
    "patch_embed.proj.weight",
    "blocks.0.attn.qkv.weight",
    "blocks.11.mlp.fc2.weight",
)


class Tee:
    """Mirror intentional terminal output to the ignored raw smoke log."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def cuda_memory() -> dict[str, float]:
    mib = 1024**2
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / mib, 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / mib, 2),
        "max_allocated_mib_so_far": round(
            torch.cuda.max_memory_allocated() / mib, 2
        ),
        "max_reserved_mib_so_far": round(torch.cuda.max_memory_reserved() / mib, 2),
    }


def synchronize() -> None:
    torch.cuda.synchronize()


def verify_loaded_weight(model, weight_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, dict):
        raise TypeError("pretrained checkpoint has no tensor state dictionary")
    exact = {}
    for key in WEIGHT_SENTINELS:
        source = state.get(key)
        loaded = model.base.state_dict().get(key)
        exact[key] = bool(
            torch.is_tensor(source)
            and loaded is not None
            and tuple(source.shape) == tuple(loaded.shape)
            and torch.equal(source.cpu(), loaded.detach().cpu())
        )
    digest = sha256_file(weight_path)
    result = {
        "path": str(weight_path),
        "size_bytes": weight_path.stat().st_size,
        "sha256": digest,
        "sha256_matches_t006_a": digest == EXPECTED_WEIGHT_SHA256,
        "sentinel_exact_matches": exact,
        "position_embedding_shape": list(model.base.pos_embed.shape),
    }
    result["passed"] = bool(
        result["sha256_matches_t006_a"]
        and all(exact.values())
        and result["position_embedding_shape"] == [1, 129, 384]
    )
    return result


def gradient_summary(model) -> dict[str, dict[str, Any]]:
    parameters = dict(model.named_parameters())
    summary = {}
    for name in ("base.patch_embed.proj.weight", "classifier.weight"):
        parameter = parameters[name]
        gradient = parameter.grad
        summary[name] = {
            "present": gradient is not None,
            "finite": bool(gradient is not None and torch.isfinite(gradient).all()),
            "norm": float(gradient.norm()) if gradient is not None else None,
        }
    return summary


def extract_features(model, dataset, indices: list[int], batch_size: int) -> dict:
    features = []
    pids = []
    pairs = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(indices), batch_size):
            samples = [dataset[index] for index in indices[offset : offset + batch_size]]
            batch = collate_more(samples)
            images = batch["images"].cuda(non_blocking=True)
            output = model(images)
            features.append(output.cpu())
            pids.extend(batch["pids"].tolist())
            pairs.extend(batch["pair_ids"].tolist())
    synchronize()
    elapsed = time.perf_counter() - start
    feature_tensor = torch.cat(features)
    return {
        "features": feature_tensor,
        "pids": pids,
        "pairs": pairs,
        "elapsed_seconds": elapsed,
        "images_per_second": len(indices) / elapsed,
    }


def load_config(config_path: Path, weight_path: Path):
    cfg = upstream_cfg.clone()
    cfg.merge_from_file(str(config_path))
    cfg.MODEL.PRETRAIN_PATH = str(weight_path)
    checks = validate_t006_smoke_config(cfg)
    return cfg, checks


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.config.resolve()
    weight_path = args.weight.resolve()
    data_root = args.data_root.resolve()
    protocol_root = args.protocol_root.resolve()
    report: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "S001",
        "task": "T006-D",
        "kind": "single-batch engineering smoke and profiling; not paper evidence",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "blocked",
        "evidence_boundary": {
            "proves_if_passed": (
                "one fixed real-data train/eval path can execute on this environment"
            ),
            "does_not_prove": [
                "training convergence",
                "baseline performance",
                "method effectiveness",
                "official-test performance",
            ],
            "official_test_metrics_computed": False,
            "paper_table_eligible": False,
        },
        "paths": {
            "config": str(config_path),
            "weight": str(weight_path),
            "data_root": str(data_root),
            "protocol_root": str(protocol_root),
            "raw_log": str(args.log.resolve()),
        },
        "git": git_state(),
        "blockers": [],
    }

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("S001 requires cuda:0, but CUDA is unavailable")
        if not weight_path.is_file():
            raise FileNotFoundError(f"pretrained weight not found: {weight_path}")

        cfg, frozen_checks = load_config(config_path, weight_path)
        seed = int(cfg.SOLVER.SEED)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        batch_size = int(cfg.SOLVER.IMS_PER_BATCH)
        instances = int(cfg.DATALOADER.NUM_INSTANCE)
        identities = batch_size // instances
        bundle = build_more_data_bundle(
            data_root,
            protocol_root,
            identities_per_batch=identities,
            instances_per_identity=instances,
            eval_batch_size=int(cfg.TEST.IMS_PER_BATCH),
            num_workers=int(cfg.DATALOADER.NUM_WORKERS),
            seed=seed,
            pin_memory=True,
        )
        num_classes = bundle.datasets["train"].num_identities
        train_batch = next(iter(bundle.train_loader))
        train_pid_counts = {
            str(pid): train_batch["pids"].tolist().count(pid)
            for pid in sorted(set(train_batch["pids"].tolist()))
        }

        print("building frozen DeiT-Small global model")
        model = make_model(cfg, num_class=num_classes, camera_num=0, view_num=0)
        weight_check = verify_loaded_weight(model, weight_path)
        if not weight_check["passed"]:
            raise RuntimeError("pretrained weight verification failed after model load")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        device = torch.device("cuda:0")
        model = model.to(device)
        memory = {"after_model_to_cuda": cuda_memory()}
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(cfg.SOLVER.BASE_LR),
            weight_decay=float(cfg.SOLVER.WEIGHT_DECAY),
        )
        triplet = TripletLoss(float(cfg.SOLVER.MARGIN))

        images = train_batch["images"].to(device, non_blocking=True)
        pids = train_batch["pids"].to(device, non_blocking=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        classifier_before = model.classifier.weight.detach().clone()

        synchronize()
        forward_start = time.perf_counter()
        logits, global_features = model(images, label=pids)
        synchronize()
        forward_seconds = time.perf_counter() - forward_start
        memory["after_forward"] = cuda_memory()

        label_smoothing = 0.1 if cfg.MODEL.IF_LABELSMOOTH == "on" else 0.0
        id_loss = F.cross_entropy(logits, pids, label_smoothing=label_smoothing)
        triplet_loss, hardest_positive, hardest_negative = triplet(global_features, pids)
        total_loss = (
            float(cfg.MODEL.ID_LOSS_WEIGHT) * id_loss
            + float(cfg.MODEL.TRIPLET_LOSS_WEIGHT) * triplet_loss
        )
        losses_finite = bool(
            torch.isfinite(torch.stack([id_loss, triplet_loss, total_loss])).all()
        )
        if not losses_finite:
            raise RuntimeError("ID/triplet/total loss contains NaN or Inf")

        synchronize()
        backward_start = time.perf_counter()
        total_loss.backward()
        synchronize()
        backward_seconds = time.perf_counter() - backward_start
        gradients = gradient_summary(model)
        if not all(item["present"] and item["finite"] for item in gradients.values()):
            raise RuntimeError("required gradients are missing or non-finite")
        memory["after_backward"] = cuda_memory()

        synchronize()
        step_start = time.perf_counter()
        optimizer.step()
        synchronize()
        optimizer_step_seconds = time.perf_counter() - step_start
        classifier_changed = not torch.equal(
            classifier_before, model.classifier.weight.detach()
        )
        if not classifier_changed:
            raise RuntimeError("optimizer step did not change classifier weights")
        memory["after_optimizer_step"] = cuda_memory()

        train_result = {
            "input_shape": list(images.shape),
            "pid_shape": list(pids.shape),
            "pid_counts": train_pid_counts,
            "logit_shape": list(logits.shape),
            "global_feature_shape": list(global_features.shape),
            "id_loss": float(id_loss.detach()),
            "triplet_loss": float(triplet_loss.detach()),
            "total_loss": float(total_loss.detach()),
            "losses_finite": losses_finite,
            "hardest_positive_mean": float(hardest_positive.mean().detach()),
            "hardest_negative_mean": float(hardest_negative.mean().detach()),
            "gradients": gradients,
            "optimizer_step_completed": True,
            "classifier_weight_changed": classifier_changed,
        }

        optimizer.zero_grad(set_to_none=True)
        del classifier_before, logits, global_features, id_loss, triplet_loss, total_loss
        del hardest_positive, hardest_negative
        torch.cuda.empty_cache()

        selection = select_dev_smoke_indices(
            bundle.datasets["dev_query"].records,
            bundle.datasets["dev_gallery"].records,
            images_per_side=2,
        )
        model.eval()
        query = extract_features(
            model,
            bundle.datasets["dev_query"],
            selection["query_indices"],
            int(cfg.TEST.IMS_PER_BATCH),
        )
        gallery = extract_features(
            model,
            bundle.datasets["dev_gallery"],
            selection["gallery_indices"],
            int(cfg.TEST.IMS_PER_BATCH),
        )
        memory["after_dev_feature_extraction"] = cuda_memory()
        if not torch.isfinite(query["features"]).all() or not torch.isfinite(
            gallery["features"]
        ).all():
            raise RuntimeError("dev features contain NaN or Inf")
        dev_metrics = evaluate_more(
            query["features"],
            query["pids"],
            query["pairs"],
            gallery["features"],
            gallery["pids"],
            gallery["pairs"],
            metric="cosine",
        )
        train_compute_seconds = (
            forward_seconds + backward_seconds + optimizer_step_seconds
        )
        steps_per_epoch = len(bundle.train_loader)
        compute_only_epoch_seconds = train_compute_seconds * steps_per_epoch
        peak_allocated_mib = memory["after_optimizer_step"][
            "max_allocated_mib_so_far"
        ]
        gpu_total_memory_mib = (
            torch.cuda.get_device_properties(0).total_memory / 1024**2
        )

        report.update(
            {
                "status": "pass",
                "environment": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "compiled_cuda": torch.version.cuda,
                    "device": str(device),
                    "gpu": torch.cuda.get_device_name(0),
                    "gpu_total_memory_mib": round(gpu_total_memory_mib, 2),
                    "amp_enabled": False,
                },
                "configuration": {
                    "seed": seed,
                    "image_size": list(cfg.INPUT.SIZE_TRAIN),
                    "stride_size": list(cfg.MODEL.STRIDE_SIZE),
                    "num_classes": num_classes,
                    "embedding_dim": int(model.in_planes),
                    "batch_size": batch_size,
                    "identities_per_batch": identities,
                    "instances_per_identity": instances,
                    "optimizer": cfg.SOLVER.OPTIMIZER_NAME,
                    "learning_rate": float(cfg.SOLVER.BASE_LR),
                    "triplet_margin": float(cfg.SOLVER.MARGIN),
                    "label_smoothing": label_smoothing,
                    "jpm": bool(cfg.MODEL.JPM),
                    "sie_camera": bool(cfg.MODEL.SIE_CAMERA),
                    "sie_view": bool(cfg.MODEL.SIE_VIEW),
                    "reranking": bool(cfg.TEST.RE_RANKING),
                    "frozen_checks": frozen_checks,
                },
                "model": {
                    "parameters_total": sum(p.numel() for p in model.parameters()),
                    "parameters_trainable": sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                    "pretrained_weight": weight_check,
                },
                "train_step": train_result,
                "dev_smoke_subset": {
                    "selection": selection["pairs"],
                    "query_feature_shape": list(query["features"].shape),
                    "gallery_feature_shape": list(gallery["features"].shape),
                    "features_finite": True,
                    "metrics": dev_metrics,
                    "warning": (
                        "tiny subset after one optimizer step; metrics are pipeline-only"
                    ),
                },
                "timing": {
                    "train_forward_seconds": forward_seconds,
                    "train_backward_seconds": backward_seconds,
                    "optimizer_step_seconds": optimizer_step_seconds,
                    "dev_query_feature_seconds": query["elapsed_seconds"],
                    "dev_gallery_feature_seconds": gallery["elapsed_seconds"],
                    "dev_total_images_per_second": (
                        (len(selection["query_indices"]) + len(selection["gallery_indices"]))
                        / (query["elapsed_seconds"] + gallery["elapsed_seconds"])
                    ),
                    "train_compute_seconds_per_step": train_compute_seconds,
                    "train_steps_per_epoch_at_batch4": steps_per_epoch,
                    "compute_only_epoch_minutes_lower_bound": (
                        compute_only_epoch_seconds / 60.0
                    ),
                    "estimate_limitations": (
                        "one measured step; excludes data wait, evaluation, logging, "
                        "checkpointing, thermal throttling, and epoch-to-epoch variation"
                    ),
                },
                "cuda_memory": memory,
                "fallbacks": [],
                "t007_compute_recommendation": {
                    "local_batch4_is_memory_viable": True,
                    "measured_peak_allocated_mib": peak_allocated_mib,
                    "measured_gpu_total_memory_mib": round(gpu_total_memory_mib, 2),
                    "measured_peak_fraction": peak_allocated_mib / gpu_total_memory_mib,
                    "preferred_full_training_environment": "server",
                    "provisional_server_vram": (
                        "at least 8 GiB; 12 GiB preferred for larger PK batches and headroom"
                    ),
                    "reason": (
                        "the local 4 GiB GPU is sufficient for debugging at batch 4, "
                        "but complete baseline runs and later repeated seeds benefit from "
                        "larger PK batches, higher throughput, and avoiding prolonged "
                        "35 W laptop-GPU runs"
                    ),
                    "evidence_strength": (
                        "server choice is supported by measured batch-4 memory/time; "
                        "the exact larger-batch memory is a planning estimate and must be "
                        "confirmed by a target-server smoke before full training"
                    ),
                },
            }
        )
        print("S001 train and tiny dev paths passed")
        print(
            f"shapes: images={train_result['input_shape']}, "
            f"logits={train_result['logit_shape']}, "
            f"features={train_result['global_feature_shape']}"
        )
        print(
            f"losses: id={train_result['id_loss']:.6f}, "
            f"triplet={train_result['triplet_loss']:.6f}, "
            f"total={train_result['total_loss']:.6f}"
        )
        print(
            "peak CUDA MiB: "
            f"allocated={torch.cuda.max_memory_allocated() / 1024**2:.2f}, "
            f"reserved={torch.cuda.max_memory_reserved() / 1024**2:.2f}"
        )
        print(
            "tiny dev query/gallery features: "
            f"{list(query['features'].shape)}/{list(gallery['features'].shape)}"
        )
    except Exception as error:
        report["blockers"].append(f"{type(error).__name__}: {error}")
        report["error_traceback"] = traceback.format_exc()
        if torch.cuda.is_available():
            report["cuda_memory_at_failure"] = cuda_memory()
        print("S001 blocked")
        traceback.print_exc()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "more" / "deit_small_global_smoke.yml",
    )
    parser.add_argument(
        "--weight",
        type=Path,
        default=(
            PROJECT_ROOT
            / "weights"
            / "deit_small_distilled_patch16_224-649709d9.pth"
        ),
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
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "t006_smoke.json",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=PROJECT_ROOT / "logs" / "t006_s001.log",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output = args.output.resolve()
    args.log = args.log.resolve()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w", encoding="utf-8") as log_handle:
        tee_out = Tee(sys.stdout, log_handle)
        tee_err = Tee(sys.stderr, log_handle)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            print("S001 T006-D smoke starting")
            report = run_smoke(args)
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"status: {report['status']}")
            print(f"report: {args.output}")
            print(f"raw log: {args.log}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
