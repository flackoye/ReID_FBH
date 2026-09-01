"""Generate T008 dev-query contact sheets before any metric evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reid_fbh.data import (
    T008_OCCLUSION_CONDITIONS,
    MoreDataset,
    apply_query_occlusion,
    make_more_transform,
)


PIXEL_MEAN = (0.5, 0.5, 0.5)
PIXEL_STD = (0.5, 0.5, 0.5)
CELL_WIDTH = 128
CELL_HEIGHT = 256
LABEL_HEIGHT = 24
ROW_LABEL_WIDTH = 190


def display_image(tensor: torch.Tensor) -> Image.Image:
    mean = tensor.new_tensor(PIXEL_MEAN).view(3, 1, 1)
    std = tensor.new_tensor(PIXEL_STD).view(3, 1, 1)
    return TF.to_pil_image((tensor * std + mean).clamp(0.0, 1.0))


def select_distinct_identities(dataset: MoreDataset, count: int) -> list[int]:
    selected = []
    seen = set()
    for index, record in enumerate(dataset.records):
        if record.original_pid in seen:
            continue
        seen.add(record.original_pid)
        selected.append(index)
        if len(selected) == count:
            return selected
    raise RuntimeError(
        f"dataset has only {len(selected)} distinct identities; required {count}"
    )


def draw_sheet(
    *,
    pair_id: int,
    dataset: MoreDataset,
    sample_indices: list[int],
    output_path: Path,
) -> list[dict]:
    labels = ["clean"] + [condition.name for condition in T008_OCCLUSION_CONDITIONS]
    sheet = Image.new(
        "RGB",
        (
            ROW_LABEL_WIDTH + len(labels) * CELL_WIDTH,
            LABEL_HEIGHT + len(sample_indices) * (LABEL_HEIGHT + CELL_HEIGHT),
        ),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(labels):
        x = ROW_LABEL_WIDTH + column * CELL_WIDTH
        draw.text((x + 3, 5), label, fill="black")

    sample_reports = []
    for row, sample_index in enumerate(sample_indices):
        sample = dataset[sample_index]
        tensor = sample["image"]
        y_label = LABEL_HEIGHT + row * (LABEL_HEIGHT + CELL_HEIGHT)
        y_image = y_label + LABEL_HEIGHT
        draw.text(
            (4, y_label + 3),
            f"pair{pair_id:02d} pid={sample['original_pid']}",
            fill="black",
        )
        draw.text((4, y_label + 15), f"num={dataset.records[sample_index].image_number}", fill="black")

        sheet.paste(display_image(tensor), (ROW_LABEL_WIDTH, y_image))
        condition_reports = [{"condition": "clean", "mask": None}]
        for column, condition in enumerate(T008_OCCLUSION_CONDITIONS, start=1):
            occluded, metadata = apply_query_occlusion(
                tensor,
                relative_path=sample["relative_path"],
                condition=condition,
            )
            sheet.paste(
                display_image(occluded),
                (ROW_LABEL_WIDTH + column * CELL_WIDTH, y_image),
            )
            condition_reports.append({"condition": condition.name, "mask": metadata})
        sample_reports.append(
            {
                "pair_id": pair_id,
                "original_pid": int(sample["original_pid"]),
                "relative_path": sample["relative_path"],
                "conditions": condition_reports,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return sample_reports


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
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "t008" / "V001",
    )
    parser.add_argument("--samples-per-pair", type=int, default=2)
    args = parser.parse_args()
    if args.samples_per_pair < 2:
        raise ValueError("samples-per-pair must be at least 2")

    transform = make_more_transform(
        train=False,
        pixel_mean=PIXEL_MEAN,
        pixel_std=PIXEL_STD,
    )
    all_samples = []
    sheet_paths = []
    for pair_id in range(1, 7):
        dataset = MoreDataset(
            args.data_root,
            [args.protocol_root / f"pair{pair_id:02d}" / "dev_query.txt"],
            transform,
        )
        sample_indices = select_distinct_identities(dataset, args.samples_per_pair)
        output_path = args.output_dir / f"pair{pair_id:02d}_contact_sheet.png"
        all_samples.extend(
            draw_sheet(
                pair_id=pair_id,
                dataset=dataset,
                sample_indices=sample_indices,
                output_path=output_path,
            )
        )
        sheet_paths.append(str(output_path.resolve()))

    report = {
        "task": "T008-B",
        "artifact": "V001 pre-metric visual semantic audit",
        "dataset_split": "dev_query",
        "gallery_modified": False,
        "metrics_computed": False,
        "pixel_mean": list(PIXEL_MEAN),
        "pixel_std": list(PIXEL_STD),
        "conditions": ["clean"]
        + [condition.name for condition in T008_OCCLUSION_CONDITIONS],
        "samples_per_pair": args.samples_per_pair,
        "contact_sheets": sheet_paths,
        "samples": all_samples,
    }
    report_path = args.output_dir / "mask_metadata.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("T008-B contact sheets generated; no model metrics were computed")
    for path in sheet_paths:
        print(path)
    print(f"metadata: {report_path.resolve()}")


if __name__ == "__main__":
    main()
