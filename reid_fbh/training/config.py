"""Load and freeze the one T007 DeiT-Small global configuration."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any


def _ensure_upstream(project_root: Path) -> None:
    upstream = str((project_root / "third_party" / "TransReID").resolve())
    if upstream not in sys.path:
        sys.path.insert(0, upstream)


def load_baseline_config(config_path: Path, project_root: Path):
    """Merge one YAML file into the vendored TransReID defaults."""
    config_path = Path(config_path).resolve()
    project_root = Path(project_root).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"baseline config missing: {config_path}")
    _ensure_upstream(project_root)
    from config import cfg as upstream_cfg  # type: ignore[import-not-found]

    cfg = upstream_cfg.clone()
    cfg.merge_from_file(str(config_path))
    cfg.freeze()
    return cfg


def config_fingerprint(cfg) -> str:
    """Hash the fully resolved configuration, including inherited defaults."""
    return hashlib.sha256(cfg.dump(sort_keys=True).encode("utf-8")).hexdigest()


def validate_baseline_config(cfg) -> dict[str, bool]:
    """Reject silent changes to the T007 model, protocol-facing recipe, or scope."""
    checks: dict[str, bool] = {
        "model_is_transformer": cfg.MODEL.NAME == "transformer",
        "transformer_is_deit_small": (
            cfg.MODEL.TRANSFORMER_TYPE == "deit_small_patch16_224_TransReID"
        ),
        "imagenet_pretraining": cfg.MODEL.PRETRAIN_CHOICE == "imagenet",
        "bnneck": cfg.MODEL.NECK == "bnneck",
        "global_only": not bool(cfg.MODEL.JPM),
        "sie_camera_disabled": not bool(cfg.MODEL.SIE_CAMERA),
        "sie_view_disabled": not bool(cfg.MODEL.SIE_VIEW),
        "reranking_disabled": not bool(cfg.TEST.RE_RANKING),
        "train_size": list(cfg.INPUT.SIZE_TRAIN) == [256, 128],
        "test_size": list(cfg.INPUT.SIZE_TEST) == [256, 128],
        "stride": list(cfg.MODEL.STRIDE_SIZE) == [16, 16],
        "pixel_mean": list(cfg.INPUT.PIXEL_MEAN) == [0.5, 0.5, 0.5],
        "pixel_std": list(cfg.INPUT.PIXEL_STD) == [0.5, 0.5, 0.5],
        "flip_probability": float(cfg.INPUT.PROB) == 0.5,
        "random_erasing_probability": float(cfg.INPUT.RE_PROB) == 0.8,
        "padding": int(cfg.INPUT.PADDING) == 10,
        "softmax_id": cfg.MODEL.ID_LOSS_TYPE == "softmax",
        "id_weight": float(cfg.MODEL.ID_LOSS_WEIGHT) == 1.0,
        "triplet_weight": float(cfg.MODEL.TRIPLET_LOSS_WEIGHT) == 1.0,
        "triplet_enabled": cfg.MODEL.METRIC_LOSS_TYPE == "triplet",
        "soft_margin_triplet": bool(cfg.MODEL.NO_MARGIN),
        "label_smoothing_disabled": cfg.MODEL.IF_LABELSMOOTH == "off",
        "center_disabled": cfg.MODEL.IF_WITH_CENTER == "no",
        "pk_sampler": cfg.DATALOADER.SAMPLER == "softmax_triplet",
        "instances_per_identity": int(cfg.DATALOADER.NUM_INSTANCE) == 4,
        "batch_size": int(cfg.SOLVER.IMS_PER_BATCH) == 64,
        "batch_is_valid_pk": (
            int(cfg.SOLVER.IMS_PER_BATCH) % int(cfg.DATALOADER.NUM_INSTANCE) == 0
            and int(cfg.SOLVER.IMS_PER_BATCH) // int(cfg.DATALOADER.NUM_INSTANCE) >= 2
        ),
        "optimizer": cfg.SOLVER.OPTIMIZER_NAME == "SGD",
        "base_lr": float(cfg.SOLVER.BASE_LR) == 0.005,
        "weight_decay": float(cfg.SOLVER.WEIGHT_DECAY) == 0.0001,
        "weight_decay_bias": float(cfg.SOLVER.WEIGHT_DECAY_BIAS) == 0.0001,
        "bias_lr_factor": float(cfg.SOLVER.BIAS_LR_FACTOR) == 1.0,
        "momentum": float(cfg.SOLVER.MOMENTUM) == 0.9,
        "max_epochs": int(cfg.SOLVER.MAX_EPOCHS) == 120,
        "warmup_epochs": int(cfg.SOLVER.WARMUP_EPOCHS) == 5,
        "checkpoint_period": int(cfg.SOLVER.CHECKPOINT_PERIOD) == 10,
        "eval_period": int(cfg.SOLVER.EVAL_PERIOD) == 10,
        "eval_feature_before_bn": cfg.TEST.NECK_FEAT == "before",
        "eval_feature_normalized": cfg.TEST.FEAT_NORM == "yes",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"T007 frozen baseline configuration checks failed: {failed}")
    return checks


def config_summary(cfg) -> dict[str, Any]:
    return {
        "model": cfg.MODEL.TRANSFORMER_TYPE,
        "image_size": list(cfg.INPUT.SIZE_TRAIN),
        "stride": list(cfg.MODEL.STRIDE_SIZE),
        "batch_size": int(cfg.SOLVER.IMS_PER_BATCH),
        "instances_per_identity": int(cfg.DATALOADER.NUM_INSTANCE),
        "optimizer": cfg.SOLVER.OPTIMIZER_NAME,
        "base_lr": float(cfg.SOLVER.BASE_LR),
        "epochs": int(cfg.SOLVER.MAX_EPOCHS),
        "seed": int(cfg.SOLVER.SEED),
        "jpm": bool(cfg.MODEL.JPM),
        "sie_camera": bool(cfg.MODEL.SIE_CAMERA),
        "sie_view": bool(cfg.MODEL.SIE_VIEW),
        "reranking": bool(cfg.TEST.RE_RANKING),
    }
