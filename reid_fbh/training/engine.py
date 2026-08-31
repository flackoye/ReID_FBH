"""One-model training and project-owned MoRe evaluation loops."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from reid_fbh.evaluation import evaluate_more


def ensure_upstream(project_root: Path) -> None:
    upstream = str((Path(project_root) / "third_party" / "TransReID").resolve())
    if upstream not in sys.path:
        sys.path.insert(0, upstream)


def build_model(cfg, *, num_classes: int, project_root: Path, load_pretrained: bool):
    ensure_upstream(project_root)
    from model import make_model  # type: ignore[import-not-found]

    model_cfg = cfg.clone()
    model_cfg.defrost()
    if not load_pretrained:
        model_cfg.MODEL.PRETRAIN_CHOICE = "none"
        model_cfg.MODEL.PRETRAIN_PATH = ""
    model_cfg.freeze()
    return make_model(model_cfg, num_class=num_classes, camera_num=0, view_num=0)


def create_optimizer(cfg, model) -> torch.optim.Optimizer:
    """Match the vendored TransReID per-parameter SGD recipe without center loss."""
    parameter_groups = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        learning_rate = float(cfg.SOLVER.BASE_LR)
        weight_decay = float(cfg.SOLVER.WEIGHT_DECAY)
        if "bias" in name:
            learning_rate *= float(cfg.SOLVER.BIAS_LR_FACTOR)
            weight_decay = float(cfg.SOLVER.WEIGHT_DECAY_BIAS)
        if bool(cfg.SOLVER.LARGE_FC_LR) and (
            "classifier" in name or "arcface" in name
        ):
            learning_rate *= 2.0
        parameter_groups.append(
            {"params": [parameter], "lr": learning_rate, "weight_decay": weight_decay}
        )
    if cfg.SOLVER.OPTIMIZER_NAME != "SGD":
        raise ValueError("T007 baseline only supports the frozen SGD optimizer")
    return torch.optim.SGD(parameter_groups, momentum=float(cfg.SOLVER.MOMENTUM))


def create_scheduler(cfg, optimizer, project_root: Path):
    ensure_upstream(project_root)
    from solver.scheduler_factory import create_scheduler as upstream_create_scheduler

    return upstream_create_scheduler(cfg, optimizer)


def create_triplet_loss(cfg, project_root: Path):
    ensure_upstream(project_root)
    from loss.triplet_loss import TripletLoss  # type: ignore[import-not-found]

    margin = None if bool(cfg.MODEL.NO_MARGIN) else float(cfg.SOLVER.MARGIN)
    return TripletLoss(margin)


def train_one_epoch(
    *,
    model,
    loader,
    optimizer,
    scaler,
    triplet_loss,
    device: torch.device,
    cfg,
    epoch: int,
    global_step: int,
    log_period: int,
) -> tuple[dict[str, Any], int]:
    model.train()
    start = time.perf_counter()
    totals = {"id_loss": 0.0, "triplet_loss": 0.0, "total_loss": 0.0, "correct": 0}
    images_seen = 0
    steps = 0
    amp_overflow_retries = 0
    for steps, batch in enumerate(loader, start=1):
        images = batch["images"].to(device, non_blocking=True)
        pids = batch["pids"].to(device, non_blocking=True)
        retries_for_batch = 0
        while True:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, features = model(images, label=pids)
                id_loss = F.cross_entropy(logits, pids)
            # The vendored triplet implementation takes sqrt after clamping tiny
            # pairwise distances. In FP16 the clamp value underflows to zero and can
            # yield non-finite gradients at sqrt(0), so distance mining stays FP32.
            with torch.amp.autocast(device_type=device.type, enabled=False):
                metric_loss, _, _ = triplet_loss(features.float(), pids)
            total_loss = (
                float(cfg.MODEL.ID_LOSS_WEIGHT) * id_loss.float()
                + float(cfg.MODEL.TRIPLET_LOSS_WEIGHT) * metric_loss
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"non-finite loss at epoch {epoch}, step {steps}: {float(total_loss)}"
                )
            scale_before = float(scaler.get_scale())
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            gradients_finite = bool(gradients) and all(
                torch.isfinite(gradient).all() for gradient in gradients
            )
            if gradients_finite:
                scaler.step(optimizer)
                scaler.update()
                break

            # Dynamic loss scaling is expected to skip an optimizer update and
            # reduce its scale after overflow. Retry the same batch so global_step
            # counts actual updates rather than failed AMP attempts.
            if device.type != "cuda":
                raise FloatingPointError(
                    f"non-finite gradients without CUDA AMP at epoch {epoch}, step {steps}"
                )
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            retries_for_batch += 1
            amp_overflow_retries += 1
            if (
                scale_after >= scale_before
                or retries_for_batch > 8
            ):
                nonfinite_names = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                ]
                raise FloatingPointError(
                    f"persistent non-finite gradients at epoch {epoch}, step {steps}; "
                    f"scale {scale_before}->{scale_after}; first parameters "
                    f"{nonfinite_names[:5]}"
                )

        batch_size = len(pids)
        images_seen += batch_size
        totals["id_loss"] += float(id_loss.detach()) * batch_size
        totals["triplet_loss"] += float(metric_loss.detach()) * batch_size
        totals["total_loss"] += float(total_loss.detach()) * batch_size
        totals["correct"] += int((logits.argmax(dim=1) == pids).sum())
        global_step += 1
        if log_period > 0 and steps % log_period == 0:
            print(
                f"epoch={epoch} step={steps}/{len(loader)} "
                f"loss={totals['total_loss'] / images_seen:.6f}"
            )
    if steps == 0:
        raise RuntimeError("training loader produced no batches")
    if device.type == "cuda":
        # CUDA kernels are asynchronous; synchronize before recording throughput
        # so S003 and formal epoch timings include the final queued update.
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    report = {
        "epoch": epoch,
        "steps": steps,
        "images": images_seen,
        "id_loss": totals["id_loss"] / images_seen,
        "triplet_loss": totals["triplet_loss"] / images_seen,
        "total_loss": totals["total_loss"] / images_seen,
        "id_accuracy": totals["correct"] / images_seen,
        "seconds": elapsed,
        "images_per_second": images_seen / elapsed,
        "learning_rates": sorted({float(group["lr"]) for group in optimizer.param_groups}),
        "amp_overflow_retries": amp_overflow_retries,
        "amp_scale": float(scaler.get_scale()),
    }
    if not all(
        math.isfinite(float(report[key]))
        for key in ("id_loss", "triplet_loss", "total_loss", "id_accuracy")
    ):
        raise FloatingPointError("epoch report contains a non-finite value")
    return report, global_step


def extract_features(model, loader, device: torch.device) -> dict[str, Any]:
    features = []
    pids = []
    pairs = []
    paths = []
    model.eval()
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            output = model(images)
            if output.ndim != 2 or not torch.isfinite(output).all():
                raise FloatingPointError("evaluation features are malformed or non-finite")
            features.append(output.cpu())
            pids.extend(batch["original_pids"].tolist())
            pairs.extend(batch["pair_ids"].tolist())
            paths.extend(batch["relative_paths"])
    if not features:
        raise RuntimeError("evaluation loader produced no features")
    elapsed = time.perf_counter() - start
    return {
        "features": torch.cat(features),
        "pids": pids,
        "pairs": pairs,
        "paths": paths,
        "seconds": elapsed,
    }


def evaluate_model(
    *, model, query_loader, gallery_loader, device: torch.device
) -> dict[str, Any]:
    query = extract_features(model, query_loader, device)
    gallery = extract_features(model, gallery_loader, device)
    metrics = evaluate_more(
        query["features"],
        query["pids"],
        query["pairs"],
        gallery["features"],
        gallery["pids"],
        gallery["pairs"],
        metric="cosine",
    )
    return {
        "query_feature_shape": list(query["features"].shape),
        "gallery_feature_shape": list(gallery["features"].shape),
        "query_seconds": query["seconds"],
        "gallery_seconds": gallery["seconds"],
        "metrics": metrics,
    }


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Drop per-query ranks while retaining every required aggregation."""
    return {
        "metric": metrics["metric"],
        "expected_pairs": metrics["expected_pairs"],
        "pairs": {
            pair_name: {
                key: value
                for key, value in pair_result.items()
                if key != "queries"
            }
            for pair_name, pair_result in metrics["pairs"].items()
        },
        "query_weighted": metrics["query_weighted"],
        "macro": metrics["macro"],
    }
