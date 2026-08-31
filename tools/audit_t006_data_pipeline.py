"""Audit one real MoRe train/dev batch without running model evaluation."""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch
import torchvision

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reid_fbh.data import build_more_data_bundle


def summarize_batch(batch: dict) -> dict:
    images = batch["images"]
    samples = []
    for index in range(len(images)):
        samples.append(
            {
                "pid": int(batch["pids"][index]),
                "original_pid": int(batch["original_pids"][index]),
                "camera_id": int(batch["camera_ids"][index]),
                "camera": batch["cameras"][index],
                "pair_id": int(batch["pair_ids"][index]),
                "relative_path": batch["relative_paths"][index],
            }
        )
    return {
        "image_shape": list(images.shape),
        "image_dtype": str(images.dtype),
        "image_min": float(images.min()),
        "image_max": float(images.max()),
        "finite": bool(torch.isfinite(images).all()),
        "field_lengths": {
            "images": len(images),
            "pids": len(batch["pids"]),
            "original_pids": len(batch["original_pids"]),
            "cameras": len(batch["cameras"]),
            "pair_ids": len(batch["pair_ids"]),
            "paths": len(batch["paths"]),
        },
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
        default=PROJECT_ROOT / "reports" / "t006_data_pipeline.json",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    bundle = build_more_data_bundle(
        args.data_root,
        args.protocol_root,
        identities_per_batch=2,
        instances_per_identity=2,
        eval_batch_size=4,
        num_workers=args.num_workers,
        seed=seed,
    )
    train_batch = next(iter(bundle.train_loader))
    dev_query_batch = next(iter(bundle.dev_query_loader))
    dev_gallery_batch = next(iter(bundle.dev_gallery_loader))
    summaries = {
        "train": summarize_batch(train_batch),
        "dev_query": summarize_batch(dev_query_batch),
        "dev_gallery": summarize_batch(dev_gallery_batch),
    }

    train_pid_counts = collections.Counter(train_batch["pids"].tolist())
    checks = {
        "train_shape_is_4x3x256x128": summaries["train"]["image_shape"]
        == [4, 3, 256, 128],
        "train_pk_is_2x2": sorted(train_pid_counts.values()) == [2, 2],
        "train_relabel_is_contiguous": set(bundle.datasets["train"].pids)
        == set(range(bundle.datasets["train"].num_identities)),
        "dev_query_uses_original_pid": dev_query_batch["pids"].tolist()
        == dev_query_batch["original_pids"].tolist(),
        "dev_gallery_uses_original_pid": dev_gallery_batch["pids"].tolist()
        == dev_gallery_batch["original_pids"].tolist(),
        "dev_query_is_camera_a": set(dev_query_batch["cameras"]) == {"A"},
        "dev_gallery_is_camera_b": set(dev_gallery_batch["cameras"]) == {"B"},
        "all_batches_are_finite": all(summary["finite"] for summary in summaries.values()),
        "all_batch_fields_align": all(
            len(set(summary["field_lengths"].values())) == 1
            for summary in summaries.values()
        ),
        "dev_query_order_matches_manifest": dev_query_batch["relative_paths"][0]
        == bundle.datasets["dev_query"].records[0].relative_path,
        "dev_gallery_order_matches_manifest": dev_gallery_batch["relative_paths"][0]
        == bundle.datasets["dev_gallery"].records[0].relative_path,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"MoRe data-pipeline checks failed: {failed}")

    report = {
        "task": "T006-C",
        "kind": "real-data loader audit; not a model experiment",
        "seed": seed,
        "environment": {
            "python_torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": "cpu",
        },
        "configuration": {
            "image_size": [256, 128],
            "identities_per_batch": 2,
            "instances_per_identity": 2,
            "eval_batch_size": 4,
            "num_workers": args.num_workers,
            "official_test_metrics_computed": False,
        },
        "dataset_counts": {
            name: {
                "images": len(dataset),
                "identities": dataset.num_identities,
            }
            for name, dataset in bundle.datasets.items()
        },
        "batches": summaries,
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("T006-C real MoRe data-pipeline audit passed")
    print(f"train images: {summaries['train']['image_shape']}")
    print(f"train PK relabeled PID counts: {dict(train_pid_counts)}")
    print(
        "dev query/gallery first cameras: "
        f"{dev_query_batch['cameras'][0]}/{dev_gallery_batch['cameras'][0]}"
    )
    print(f"dataset counts: {report['dataset_counts']}")
    print(f"report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
