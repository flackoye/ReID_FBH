"""Dataset primitives for the frozen MoRe v2 protocol."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


MORE_PATH_PATTERN = re.compile(
    r"^pair(?P<pair>\d+)/cam(?P<camera>[AB])/"
    r"cam(?P<filename_camera>[AB])_id_(?P<pid>\d+)_num_(?P<num>\d+)\.png$"
)
IMAGE_SIZE = (256, 128)
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class MoreRecord:
    """One protocol image with both stable and training identity metadata."""

    path: Path
    relative_path: str
    original_pid: int
    pid: int
    pair_id: int
    camera: str
    camera_id: int
    image_number: int


def parse_more_path(relative_path: str) -> dict[str, int | str]:
    """Parse and validate one MoRe relative path."""
    normalized = relative_path.strip().replace("\\", "/")
    match = MORE_PATH_PATTERN.fullmatch(normalized)
    if match is None:
        raise ValueError(f"unparseable MoRe path: {relative_path!r}")
    camera = match.group("camera")
    if camera != match.group("filename_camera"):
        raise ValueError(f"camera directory/filename mismatch: {relative_path!r}")
    return {
        "relative_path": normalized,
        "original_pid": int(match.group("pid")),
        "pair_id": int(match.group("pair")),
        "camera": camera,
        "camera_id": 0 if camera == "A" else 1,
        "image_number": int(match.group("num")),
    }


def read_manifest_paths(manifest_paths: Sequence[Path]) -> list[str]:
    """Read manifests in the supplied order and reject repeated image paths."""
    relative_paths: list[str] = []
    for manifest_path in manifest_paths:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest missing: {manifest_path}")
        relative_paths.extend(
            line.strip().replace("\\", "/")
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    duplicates = len(relative_paths) - len(set(relative_paths))
    if duplicates:
        raise ValueError(f"manifests contain {duplicates} duplicate image paths")
    return relative_paths


class MoreDataset(Dataset):
    """Read images and explicit metadata from one or more frozen manifests."""

    def __init__(
        self,
        data_root: Path,
        manifest_paths: Sequence[Path],
        transform: Callable | None = None,
        *,
        relabel: bool = False,
        validate_paths: bool = True,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.manifest_paths = tuple(Path(path).resolve() for path in manifest_paths)
        self.transform = transform
        parsed = [parse_more_path(path) for path in read_manifest_paths(self.manifest_paths)]

        original_pids = sorted({int(item["original_pid"]) for item in parsed})
        self.pid_map = (
            {original_pid: label for label, original_pid in enumerate(original_pids)}
            if relabel
            else {original_pid: original_pid for original_pid in original_pids}
        )
        self.records = tuple(
            MoreRecord(
                path=self.data_root / str(item["relative_path"]),
                relative_path=str(item["relative_path"]),
                original_pid=int(item["original_pid"]),
                pid=self.pid_map[int(item["original_pid"])],
                pair_id=int(item["pair_id"]),
                camera=str(item["camera"]),
                camera_id=int(item["camera_id"]),
                image_number=int(item["image_number"]),
            )
            for item in parsed
        )
        if validate_paths:
            missing = [record.relative_path for record in self.records if not record.path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} MoRe images referenced by manifests are missing; "
                    f"first: {missing[0]}"
                )

    @property
    def pids(self) -> list[int]:
        return [record.pid for record in self.records]

    @property
    def original_pids(self) -> list[int]:
        return [record.original_pid for record in self.records]

    @property
    def num_identities(self) -> int:
        return len(self.pid_map)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        with Image.open(record.path) as image_file:
            image = image_file.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "pid": record.pid,
            "original_pid": record.original_pid,
            "camera_id": record.camera_id,
            "camera": record.camera,
            "pair_id": record.pair_id,
            "path": str(record.path),
            "relative_path": record.relative_path,
        }


def collate_more(samples: Sequence[dict]) -> dict:
    """Stack tensors while preserving one metadata entry per image."""
    if not samples:
        raise ValueError("cannot collate an empty MoRe batch")
    images = [sample["image"] for sample in samples]
    if not all(isinstance(image, torch.Tensor) for image in images):
        raise TypeError("all images must be tensors before collation")
    return {
        "images": torch.stack(images),
        "pids": torch.tensor([sample["pid"] for sample in samples], dtype=torch.int64),
        "original_pids": torch.tensor(
            [sample["original_pid"] for sample in samples], dtype=torch.int64
        ),
        "camera_ids": torch.tensor(
            [sample["camera_id"] for sample in samples], dtype=torch.int64
        ),
        "cameras": tuple(sample["camera"] for sample in samples),
        "pair_ids": torch.tensor(
            [sample["pair_id"] for sample in samples], dtype=torch.int64
        ),
        "paths": tuple(sample["path"] for sample in samples),
        "relative_paths": tuple(sample["relative_path"] for sample in samples),
    }


def make_more_transform(
    *,
    train: bool,
    image_size: tuple[int, int] = IMAGE_SIZE,
    pixel_mean: tuple[float, float, float] = PIXEL_MEAN,
    pixel_std: tuple[float, float, float] = PIXEL_STD,
    flip_probability: float = 0.5,
    random_erasing_probability: float = 0.5,
    padding: int = 10,
):
    """Create the stochastic train or deterministic evaluation preprocessing."""
    if len(pixel_mean) != 3 or len(pixel_std) != 3:
        raise ValueError("pixel_mean and pixel_std must each contain three values")
    if not 0.0 <= flip_probability <= 1.0:
        raise ValueError("flip_probability must be in [0, 1]")
    if not 0.0 <= random_erasing_probability <= 1.0:
        raise ValueError("random_erasing_probability must be in [0, 1]")
    if padding < 0:
        raise ValueError("padding must be non-negative")
    if train:
        return T.Compose(
            [
                T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(p=flip_probability),
                T.Pad(padding),
                T.RandomCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=pixel_mean, std=pixel_std),
                T.RandomErasing(p=random_erasing_probability, value="random"),
            ]
        )
    return T.Compose(
        [
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=pixel_mean, std=pixel_std),
        ]
    )
