"""Run a frozen T008 query-only occlusion diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from torch.utils.data import DataLoader

from reid_fbh.data import (
    T008_OCCLUSION_CONDITIONS,
    MoreDataset,
    OccludedQueryDataset,
    collate_more,
    make_more_transform,
)
from reid_fbh.evaluation import evaluate_more
from reid_fbh.experiments.t008_diagnostic import (
    ordered_query_rows,
    paired_ap_differences,
    paired_bootstrap_mean,
    per_pair_means,
)
from reid_fbh.experiments.t008_freeze import validate_official_freeze
from reid_fbh.training.checkpoint import load_model_checkpoint
from reid_fbh.training.config import (
    config_fingerprint,
    load_baseline_config,
    validate_baseline_config,
)
from reid_fbh.training.engine import build_model, compact_metrics, extract_features
from reid_fbh.training.runtime import (
    atomic_write_json,
    environment_summary,
    git_state,
    protocol_fingerprint,
)


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def pair_manifests(protocol_root: Path, filename: str) -> list[Path]:
    return [protocol_root / f"pair{pair_id:02d}" / filename for pair_id in range(1, 7)]


def make_loader(
    dataset,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_more,
        pin_memory=pin_memory,
    )


def evaluate_features(query: dict, gallery: dict) -> dict:
    return evaluate_more(
        query["features"],
        query["pids"],
        query["pairs"],
        gallery["features"],
        gallery["pids"],
        gallery["pairs"],
        metric="cosine",
    )


def validate_contract(spec: dict) -> None:
    expected_conditions = {
        (condition.position, condition.ratio)
        for condition in T008_OCCLUSION_CONDITIONS
    }
    actual_conditions = {
        (str(position), float(ratio))
        for position in spec["occlusion"]["positions"]
        for ratio in spec["occlusion"]["ratios"]
    }
    split = spec.get("split")
    expected_experiment = {"dev": "D001", "official": "D002"}.get(split)
    checks = {
        "experiment_matches_split": spec.get("experiment_id") == expected_experiment,
        "split_is_supported": split in {"dev", "official"},
        "conditions_match": actual_conditions == expected_conditions,
        "occlusion_seed_is_8008": int(spec["occlusion"]["seed"]) == 8008,
        "fill_is_normalized_zero": float(
            spec["occlusion"]["fill_value_normalized"]
        )
        == 0.0,
        "bootstrap_seed_is_8008": int(spec["bootstrap"]["seed"]) == 8008,
        "bootstrap_resamples_are_10000": int(spec["bootstrap"]["resamples"]) == 10_000,
        "bootstrap_confidence_is_95": float(spec["bootstrap"]["confidence"]) == 0.95,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"T008 diagnostic configuration checks failed: {failed}")


def write_per_query_csv(
    path: Path,
    *,
    clean_metrics: dict,
    condition_metrics: dict[str, dict],
    query_paths: list[str],
) -> None:
    clean_rows = ordered_query_rows(clean_metrics)
    if len(clean_rows) != len(query_paths):
        raise ValueError("clean query rows and paths do not align")
    condition_rows = {
        name: ordered_query_rows(metrics) for name, metrics in condition_metrics.items()
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    fieldnames = ["query_index", "relative_path", "pair", "pid", "clean_ap"] + [
        f"{name}_ap" for name in condition_metrics
    ]
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for index, clean in enumerate(clean_rows):
            row = {
                "query_index": index,
                "relative_path": query_paths[index],
                "pair": clean["pair"],
                "pid": clean["pid"],
                "clean_ap": clean["ap"],
            }
            for name, rows in condition_rows.items():
                paired = rows[index]
                if (
                    paired["query_index"],
                    paired["pair"],
                    paired["pid"],
                ) != (clean["query_index"], clean["pair"], clean["pid"]):
                    raise ValueError(f"condition {name} query rows do not align")
                row[f"{name}_ap"] = paired["ap"]
            writer.writerow(row)
    temporary.replace(path)


def run(spec_path: Path) -> int:
    spec_path = spec_path.resolve()
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise TypeError("T008 diagnostic configuration must be a mapping")
    validate_contract(spec)
    split = str(spec["split"])
    experiment_id = str(spec["experiment_id"])
    if split == "official":
        validate_official_freeze(
            project_root=PROJECT_ROOT,
            spec_path=spec_path,
            spec=spec,
        )
    if not torch.cuda.is_available():
        raise RuntimeError(f"{experiment_id} requires one CUDA GPU")

    output_dir = resolve_project_path(spec["output_dir"])
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(
            f"refusing to overwrite completed {experiment_id}: {summary_path}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_config_path = resolve_project_path(spec["baseline_config"])
    checkpoint_path = resolve_project_path(spec["checkpoint"])
    data_root = resolve_project_path(spec["data_root"])
    protocol_root = resolve_project_path(spec["protocol_root"])
    cfg = load_baseline_config(baseline_config_path, PROJECT_ROOT)
    validate_baseline_config(cfg)
    config_sha256 = config_fingerprint(cfg)
    protocol_sha256 = protocol_fingerprint(protocol_root)

    transform = make_more_transform(
        train=False,
        image_size=tuple(cfg.INPUT.SIZE_TEST),
        pixel_mean=tuple(cfg.INPUT.PIXEL_MEAN),
        pixel_std=tuple(cfg.INPUT.PIXEL_STD),
    )
    train_dataset = MoreDataset(
        data_root,
        pair_manifests(protocol_root, "train.txt"),
        transform=None,
        relabel=True,
        validate_paths=False,
    )
    query_manifest = "dev_query.txt" if split == "dev" else "official_query.txt"
    gallery_manifest = "dev_gallery.txt" if split == "dev" else "official_gallery.txt"
    query_dataset = MoreDataset(
        data_root,
        pair_manifests(protocol_root, query_manifest),
        transform=transform,
    )
    gallery_dataset = MoreDataset(
        data_root,
        pair_manifests(protocol_root, gallery_manifest),
        transform=transform,
    )
    batch_size = int(spec["eval_batch_size"])
    num_workers = int(spec["num_workers"])
    device = torch.device(str(spec["device"]))
    query_loader = make_loader(
        query_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )
    gallery_loader = make_loader(
        gallery_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )

    model = build_model(
        cfg,
        num_classes=train_dataset.num_identities,
        project_root=PROJECT_ROOT,
        load_pretrained=False,
    )
    model.to(device)
    checkpoint = load_model_checkpoint(
        checkpoint_path,
        model=model,
        expected_config_sha256=config_sha256,
        expected_protocol_sha256=protocol_sha256,
        map_location=device,
    )

    print(f"{experiment_id} extracting clean {split} gallery once")
    gallery = extract_features(model, gallery_loader, device)
    print(f"{experiment_id} evaluating clean {split} query")
    clean_query = extract_features(model, query_loader, device)
    clean_metrics = evaluate_features(clean_query, gallery)
    expected = spec["expected_clean"]
    observed_clean = clean_metrics["query_weighted"]
    if (
        observed_clean["rank1"] != float(expected["query_weighted_rank1"])
        or observed_clean["mAP"] != float(expected["query_weighted_mAP"])
    ):
        failure = {
            "status": "invalid",
            "reason": f"clean {split} does not exactly reproduce its frozen execution reference",
            "expected": expected,
            "observed": observed_clean,
        }
        atomic_write_json(output_dir / "failure.json", failure)
        raise RuntimeError(failure["reason"])

    condition_metrics = {}
    condition_timings = {}
    for condition in T008_OCCLUSION_CONDITIONS:
        print(f"{experiment_id} evaluating {condition.name}")
        dataset = OccludedQueryDataset(
            query_dataset,
            condition,
            seed=int(spec["occlusion"]["seed"]),
            fill_value=float(spec["occlusion"]["fill_value_normalized"]),
        )
        loader = make_loader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )
        features = extract_features(model, loader, device)
        if features["paths"] != clean_query["paths"]:
            raise RuntimeError(f"{condition.name} query order differs from clean")
        condition_timings[condition.name] = features["seconds"]
        condition_metrics[condition.name] = evaluate_features(features, gallery)

    bootstrap_args = {
        "seed": int(spec["bootstrap"]["seed"]),
        "resamples": int(spec["bootstrap"]["resamples"]),
        "confidence": float(spec["bootstrap"]["confidence"]),
    }
    condition_analysis = {}
    for name, metrics in condition_metrics.items():
        rows, differences = paired_ap_differences(clean_metrics, metrics)
        aggregate_delta = (
            clean_metrics["query_weighted"]["mAP"]
            - metrics["query_weighted"]["mAP"]
        )
        if abs(float(differences.mean()) - aggregate_delta) > 1e-12:
            raise RuntimeError(f"{name} paired AP mean does not equal delta mAP")
        condition_analysis[name] = {
            "delta_query_weighted_rank1": (
                clean_metrics["query_weighted"]["rank1"]
                - metrics["query_weighted"]["rank1"]
            ),
            "delta_query_weighted_mAP": aggregate_delta,
            "paired_ap_bootstrap": paired_bootstrap_mean(
                differences,
                **bootstrap_args,
            ),
            "per_pair_delta_mAP": per_pair_means(rows),
        }

    upper_lower = {}
    for strength in ("s15", "s30", "s45"):
        rows, differences = paired_ap_differences(
            condition_metrics[f"lower_{strength}"],
            condition_metrics[f"upper_{strength}"],
        )
        upper_lower[strength] = {
            "definition": "delta_upper_minus_delta_lower; equals lower_AP_minus_upper_AP",
            "paired_ap_bootstrap": paired_bootstrap_mean(
                differences,
                **bootstrap_args,
            ),
            "per_pair_gap": per_pair_means(rows),
        }

    write_per_query_csv(
        output_dir / "per_query_ap.csv",
        clean_metrics=clean_metrics,
        condition_metrics=condition_metrics,
        query_paths=clean_query["paths"],
    )
    summary = {
        "schema_version": 1,
        "status": "diagnostic_complete",
        "experiment_id": spec["experiment_id"],
        "kind": spec["kind"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "official_test_evaluated": split == "official",
        "model_parameters_updated": False,
        "gallery_modified": False,
        "gallery_feature_extractions": 1,
        "checkpoint": {
            "path": str(checkpoint_path),
            "experiment_id": checkpoint["experiment_id"],
            "completed_epoch": checkpoint["completed_epoch"],
        },
        "git": git_state(PROJECT_ROOT),
        "environment": environment_summary(),
        "config": spec,
        "counts": {
            "query": len(query_dataset),
            "gallery": len(gallery_dataset),
            "train_identities_for_model_construction": train_dataset.num_identities,
        },
        "feature_shapes": {
            "query": list(clean_query["features"].shape),
            "gallery": list(gallery["features"].shape),
        },
        "timings": {
            "clean_query_seconds": clean_query["seconds"],
            "clean_gallery_seconds": gallery["seconds"],
            "occluded_query_seconds": condition_timings,
        },
        "clean": compact_metrics(clean_metrics),
        "conditions": {
            name: compact_metrics(metrics) for name, metrics in condition_metrics.items()
        },
        "condition_analysis": condition_analysis,
        "upper_lower_gap": upper_lower,
        "evidence_boundary": {
            "artificial_horizontal_bands_only": True,
            "single_E001_checkpoint_only": True,
            "does_not_establish_component_semantics": True,
            "does_not_select_a_method": True,
        },
    }
    atomic_write_json(summary_path, summary)
    print(
        "clean reproduced: "
        f"Rank-1={observed_clean['rank1']:.6f}, mAP={observed_clean['mAP']:.6f}"
    )
    for name, analysis in condition_analysis.items():
        print(
            f"{name}: delta Rank-1={analysis['delta_query_weighted_rank1']:.6f}, "
            f"delta mAP={analysis['delta_query_weighted_mAP']:.6f}"
        )
    print(f"summary: {summary_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "more" / "t008_dev_occlusion.yml",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    return run(arguments.config)


if __name__ == "__main__":
    raise SystemExit(main())
