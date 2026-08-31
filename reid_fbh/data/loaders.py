"""Factories that bind the frozen v2 manifests to PyTorch DataLoaders."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .more import MoreDataset, collate_more, make_more_transform
from .sampler import PKBatchSampler


@dataclass(frozen=True)
class MoreDataBundle:
    """Datasets and loaders needed by the T006/T007 MoRe pipeline."""

    datasets: dict[str, MoreDataset]
    train_loader: DataLoader
    dev_query_loader: DataLoader
    dev_gallery_loader: DataLoader
    official_query_loader: DataLoader
    official_gallery_loader: DataLoader


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)


def _pair_manifests(protocol_root: Path, name: str) -> list[Path]:
    return [protocol_root / f"pair{pair:02d}" / name for pair in range(1, 7)]


def build_more_data_bundle(
    data_root: Path,
    protocol_root: Path,
    *,
    identities_per_batch: int = 2,
    instances_per_identity: int = 2,
    eval_batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
    image_size: tuple[int, int] = (256, 128),
    pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    flip_probability: float = 0.5,
    random_erasing_probability: float = 0.5,
    padding: int = 10,
) -> MoreDataBundle:
    """Build train/dev/official datasets without evaluating official identities."""
    data_root = Path(data_root).resolve()
    protocol_root = Path(protocol_root).resolve()
    transform_kwargs = {
        "image_size": image_size,
        "pixel_mean": pixel_mean,
        "pixel_std": pixel_std,
    }
    train_transform = make_more_transform(
        train=True,
        flip_probability=flip_probability,
        random_erasing_probability=random_erasing_probability,
        padding=padding,
        **transform_kwargs,
    )
    eval_transform = make_more_transform(train=False, **transform_kwargs)
    datasets = {
        "train": MoreDataset(
            data_root,
            _pair_manifests(protocol_root, "train.txt"),
            train_transform,
            relabel=True,
        ),
        "dev_query": MoreDataset(
            data_root,
            _pair_manifests(protocol_root, "dev_query.txt"),
            eval_transform,
        ),
        "dev_gallery": MoreDataset(
            data_root,
            _pair_manifests(protocol_root, "dev_gallery.txt"),
            eval_transform,
        ),
        "official_query": MoreDataset(
            data_root,
            _pair_manifests(protocol_root, "official_query.txt"),
            eval_transform,
        ),
        "official_gallery": MoreDataset(
            data_root,
            _pair_manifests(protocol_root, "official_gallery.txt"),
            eval_transform,
        ),
    }

    generator = torch.Generator().manual_seed(seed)
    train_sampler = PKBatchSampler(
        datasets["train"].pids,
        identities_per_batch,
        instances_per_identity,
        seed=seed,
    )
    common = {
        "num_workers": num_workers,
        "collate_fn": collate_more,
        "pin_memory": pin_memory,
        "worker_init_fn": _seed_worker if num_workers else None,
        "generator": generator,
    }
    train_loader = DataLoader(
        datasets["train"],
        batch_sampler=train_sampler,
        **common,
    )

    def evaluation_loader(name: str) -> DataLoader:
        return DataLoader(
            datasets[name],
            batch_size=eval_batch_size,
            shuffle=False,
            **common,
        )

    return MoreDataBundle(
        datasets=datasets,
        train_loader=train_loader,
        dev_query_loader=evaluation_loader("dev_query"),
        dev_gallery_loader=evaluation_loader("dev_gallery"),
        official_query_loader=evaluation_loader("official_query"),
        official_gallery_loader=evaluation_loader("official_gallery"),
    )
