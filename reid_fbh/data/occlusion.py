"""Deterministic query-tensor occlusion primitives for T008."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


T008_OCCLUSION_SEED = 8008


@dataclass(frozen=True)
class OcclusionCondition:
    """One named, matched-area horizontal-band condition."""

    name: str
    position: str
    ratio: float


T008_OCCLUSION_CONDITIONS = tuple(
    OcclusionCondition(
        name=f"{position}_s{int(ratio * 100):02d}",
        position=position,
        ratio=ratio,
    )
    for position in ("upper", "lower", "random")
    for ratio in (0.15, 0.30, 0.45)
)


def mask_height(image_height: int, ratio: float) -> int:
    """Convert a height ratio using the frozen half-up rule."""
    if image_height <= 0:
        raise ValueError("image_height must be positive")
    if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be finite and strictly between 0 and 1")
    height = math.floor(image_height * ratio + 0.5)
    if not 1 <= height < image_height:
        raise ValueError("ratio produces an invalid mask height")
    return height


def deterministic_random_top(
    *,
    relative_path: str,
    condition_name: str,
    seed: int,
    max_top: int,
) -> int:
    """Choose a stable random-band top without Python's process-randomized hash."""
    if not relative_path.strip():
        raise ValueError("relative_path must be non-empty")
    if not condition_name.strip():
        raise ValueError("condition_name must be non-empty")
    if max_top < 0:
        raise ValueError("max_top must be non-negative")
    normalized_path = relative_path.strip().replace("\\", "/")
    payload = f"{seed}\n{normalized_path}\n{condition_name}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value % (max_top + 1)


def apply_query_occlusion(
    image: torch.Tensor,
    *,
    relative_path: str,
    condition: OcclusionCondition,
    seed: int = T008_OCCLUSION_SEED,
    fill_value: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Return an occluded clone and machine-readable mask metadata.

    The input must be one normalized CHW query tensor. Gallery tensors never
    pass through this function.
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a torch.Tensor")
    if image.ndim != 3:
        raise ValueError("image must have shape [C, H, W]")
    if not image.is_floating_point():
        raise TypeError("image must be a floating-point tensor")
    if not torch.isfinite(image).all():
        raise ValueError("image must contain only finite values")
    if condition.position not in {"upper", "lower", "random"}:
        raise ValueError(f"unsupported occlusion position: {condition.position!r}")
    if not math.isfinite(fill_value):
        raise ValueError("fill_value must be finite")

    _, image_height, image_width = image.shape
    height = mask_height(image_height, condition.ratio)
    max_top = image_height - height
    if condition.position == "upper":
        top = 0
    elif condition.position == "lower":
        top = max_top
    else:
        top = deterministic_random_top(
            relative_path=relative_path,
            condition_name=condition.name,
            seed=seed,
            max_top=max_top,
        )
    bottom = top + height

    occluded = image.clone()
    occluded[:, top:bottom, :] = fill_value
    metadata = {
        "condition": condition.name,
        "position": condition.position,
        "ratio": condition.ratio,
        "seed": seed,
        "relative_path": relative_path.strip().replace("\\", "/"),
        "image_height": image_height,
        "image_width": image_width,
        "top": top,
        "bottom": bottom,
        "mask_height": height,
        "mask_width": image_width,
        "mask_area": height * image_width,
        "fill_value_normalized": fill_value,
    }
    return occluded, metadata


class OccludedQueryDataset(Dataset):
    """Apply one frozen condition after a base dataset's normalization."""

    def __init__(
        self,
        base_dataset: Dataset,
        condition: OcclusionCondition,
        *,
        seed: int = T008_OCCLUSION_SEED,
        fill_value: float = 0.0,
    ) -> None:
        self.base_dataset = base_dataset
        self.condition = condition
        self.seed = seed
        self.fill_value = fill_value

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict:
        base_sample = self.base_dataset[index]
        if not isinstance(base_sample, dict):
            raise TypeError("base query dataset samples must be dictionaries")
        if "image" not in base_sample or "relative_path" not in base_sample:
            raise KeyError("base query sample must contain image and relative_path")
        image, metadata = apply_query_occlusion(
            base_sample["image"],
            relative_path=base_sample["relative_path"],
            condition=self.condition,
            seed=self.seed,
            fill_value=self.fill_value,
        )
        sample = dict(base_sample)
        sample["image"] = image
        sample["occlusion"] = metadata
        return sample
