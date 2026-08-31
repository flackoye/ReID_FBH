"""Audit the T006-A runtime, vendored model, and official DeiT-Small weight.

This is a readiness check, not a training or performance experiment. It writes
a structured report even when a prerequisite is missing, then returns a
non-zero exit code until every T006-A check passes.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = REPOSITORY_ROOT / "third_party" / "TransReID"
DEFAULT_WEIGHT = (
    REPOSITORY_ROOT
    / "weights"
    / "deit_small_distilled_patch16_224-649709d9.pth"
)
DEFAULT_REPORT = REPOSITORY_ROOT / "reports" / "t006_environment.json"
UPSTREAM_URL = "https://github.com/damo-cv/TransReID.git"
UPSTREAM_COMMIT = "dec55046fcdfadee14e2c28e2df89305d8f7557a"
WEIGHT_URL = (
    "https://dl.fbaipublicfiles.com/deit/"
    "deit_small_distilled_patch16_224-649709d9.pth"
)
EXPECTED_VERSIONS = {
    "torch": "2.6.0+cu124",
    "torchvision": "0.21.0+cu124",
    "yacs": "0.1.8",
}


def distribution_status(distribution: str, module: str | None = None) -> dict[str, Any]:
    """Return installed/version state without importing the package."""

    module_name = module or distribution.replace("-", "_")
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {
        "installed": importlib.util.find_spec(module_name) is not None,
        "version": version,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_count(model: Any) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def build_model(torch: Any, num_classes: int) -> tuple[Any, dict[str, Any]]:
    """Build the frozen T006 DeiT-Small global configuration."""

    vendor_text = str(VENDOR_ROOT)
    if vendor_text not in sys.path:
        sys.path.insert(0, vendor_text)

    from config import cfg as upstream_cfg  # type: ignore[import-not-found]
    from model import make_model  # type: ignore[import-not-found]

    cfg = upstream_cfg.clone()
    cfg.MODEL.NAME = "transformer"
    cfg.MODEL.TRANSFORMER_TYPE = "deit_small_patch16_224_TransReID"
    cfg.MODEL.PRETRAIN_CHOICE = "none"
    cfg.MODEL.PRETRAIN_PATH = ""
    cfg.MODEL.STRIDE_SIZE = [16, 16]
    cfg.MODEL.JPM = False
    cfg.MODEL.SIE_CAMERA = False
    cfg.MODEL.SIE_VIEW = False
    cfg.INPUT.SIZE_TRAIN = [256, 128]
    cfg.INPUT.SIZE_TEST = [256, 128]
    cfg.TEST.NECK_FEAT = "after"

    model = make_model(cfg, num_class=num_classes, camera_num=0, view_num=0)
    frozen = {
        "name": cfg.MODEL.NAME,
        "transformer_type": cfg.MODEL.TRANSFORMER_TYPE,
        "image_size": list(cfg.INPUT.SIZE_TRAIN),
        "stride_size": list(cfg.MODEL.STRIDE_SIZE),
        "jpm": bool(cfg.MODEL.JPM),
        "sie_camera": bool(cfg.MODEL.SIE_CAMERA),
        "sie_view": bool(cfg.MODEL.SIE_VIEW),
        "neck_feature": cfg.TEST.NECK_FEAT,
        "num_classes_for_construction": num_classes,
        "embedding_dim": int(model.in_planes),
    }
    if frozen["embedding_dim"] != 384:
        raise RuntimeError(
            f"Expected DeiT-Small embedding dim 384, got {frozen['embedding_dim']}"
        )
    return model, frozen


def load_and_verify_weight(torch: Any, model: Any, weight_path: Path) -> dict[str, Any]:
    """Use the upstream loader, then verify representative tensors exactly."""

    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(checkpoint).__name__}")

    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a tensor state dictionary")

    sentinels = [
        "patch_embed.proj.weight",
        "blocks.0.attn.qkv.weight",
        "blocks.11.mlp.fc2.weight",
    ]
    before = {key: model.base.state_dict()[key].detach().cpu().clone() for key in sentinels}

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        model.base.load_param(str(weight_path))
    loader_output = captured.getvalue().splitlines()

    exact_matches: dict[str, bool] = {}
    changed_from_initialization: dict[str, bool] = {}
    for key in sentinels:
        loaded = model.base.state_dict()[key].detach().cpu()
        source = state.get(key)
        exact_matches[key] = bool(
            source is not None
            and tuple(source.shape) == tuple(loaded.shape)
            and torch.equal(source.cpu(), loaded)
        )
        changed_from_initialization[key] = not torch.equal(before[key], loaded)

    error_lines = [line for line in loader_output if "ERROR" in line]
    pos_embed_shape = list(model.base.pos_embed.shape)
    result = {
        "checkpoint_top_level_keys": sorted(str(key) for key in checkpoint.keys()),
        "source_tensor_count": sum(torch.is_tensor(value) for value in state.values()),
        "loader_output": loader_output,
        "loader_error_lines": error_lines,
        "sentinel_exact_matches": exact_matches,
        "sentinel_changed_from_initialization": changed_from_initialization,
        "position_embedding_shape_after_resize": pos_embed_shape,
    }
    result["passed"] = bool(
        not error_lines
        and all(exact_matches.values())
        and all(changed_from_initialization.values())
        and pos_embed_shape == [1, 129, 384]
    )
    return result


def audit(weight_path: Path, device_request: str, num_classes: int) -> dict[str, Any]:
    packages = {
        "torch": distribution_status("torch"),
        "torchvision": distribution_status("torchvision"),
        "yacs": distribution_status("yacs"),
        "timm_optional_legacy": distribution_status("timm"),
        "opencv_optional_unneeded": distribution_status("opencv-python", "cv2"),
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "task": "T006-A",
        "check_kind": "environment_and_pretrained_weight_readiness",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(REPOSITORY_ROOT),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "platform": platform.platform(),
        },
        "packages": packages,
        "vendor": {
            "path": str(VENDOR_ROOT),
            "exists": VENDOR_ROOT.is_dir(),
            "upstream_url": UPSTREAM_URL,
            "upstream_commit": UPSTREAM_COMMIT,
            "provenance_file_exists": (VENDOR_ROOT / "UPSTREAM.md").is_file(),
            "license_file_exists": (VENDOR_ROOT / "LICENSE").is_file(),
        },
        "weight": {
            "official_url": WEIGHT_URL,
            "path": str(weight_path),
            "exists": weight_path.is_file(),
        },
        "model_check": {"constructed": False, "forward_passed": False},
        "blockers": [],
    }

    if not packages["torch"]["installed"]:
        report["blockers"].append("torch is not installed")
        report["overall_status"] = "blocked"
        return report

    import torch

    report["torch_runtime"] = {
        "version": torch.__version__,
        "compiled_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ],
    }

    for required in ("torchvision", "yacs"):
        if not packages[required]["installed"]:
            report["blockers"].append(f"{required} is not installed")
    for distribution, expected in EXPECTED_VERSIONS.items():
        actual = packages[distribution]["version"]
        if actual is not None and actual != expected:
            report["blockers"].append(
                f"{distribution} version mismatch: expected {expected}, got {actual}"
            )
    if not report["vendor"]["exists"]:
        report["blockers"].append("vendored TransReID source is missing")
    if not report["vendor"]["provenance_file_exists"]:
        report["blockers"].append("TransReID provenance record is missing")
    if not report["vendor"]["license_file_exists"]:
        report["blockers"].append("TransReID license is missing")
    if not weight_path.is_file():
        report["blockers"].append("official DeiT-Small weight is missing")
    if report["blockers"]:
        report["overall_status"] = "blocked"
        return report

    try:
        model, frozen_config = build_model(torch, num_classes)
        report["model_check"].update(
            {
                "constructed": True,
                "frozen_config": frozen_config,
                "parameters": parameter_count(model),
            }
        )

        if weight_path.is_file():
            report["weight"].update(
                {
                    "size_bytes": weight_path.stat().st_size,
                    "sha256": sha256_file(weight_path),
                }
            )
            report["weight"]["load_verification"] = load_and_verify_weight(
                torch, model, weight_path
            )
            if not report["weight"]["load_verification"]["passed"]:
                report["blockers"].append("pretrained weight verification failed")
        if device_request == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device_name = device_request
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

        device = torch.device(device_name)
        model = model.to(device).eval()
        dummy = torch.zeros(1, 3, 256, 128, device=device)
        with torch.inference_mode():
            feature = model(dummy)
        report["model_check"].update(
            {
                "device": str(device),
                "input_shape": list(dummy.shape),
                "feature_shape": list(feature.shape),
                "feature_finite": bool(torch.isfinite(feature).all().item()),
                "forward_passed": list(feature.shape) == [1, 384]
                and bool(torch.isfinite(feature).all().item()),
            }
        )
        if not report["model_check"]["forward_passed"]:
            report["blockers"].append("model forward check failed")
    except Exception as error:  # Keep a structured failure for the user to share.
        report["model_check"]["error"] = f"{type(error).__name__}: {error}"
        report["blockers"].append("model construction/load/forward raised an error")

    report["overall_status"] = "pass" if not report["blockers"] else "blocked"
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=Path, default=DEFAULT_WEIGHT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-classes", type=int, default=1913)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weight_path = args.weight.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    report = audit(weight_path, args.device, args.num_classes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"status: {report['overall_status']}")
    print(f"report: {output_path}")
    if report["blockers"]:
        print("blockers:")
        for blocker in report["blockers"]:
            print(f"- {blocker}")
        return 2
    print("T006-A environment, weight, construction, and forward checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
