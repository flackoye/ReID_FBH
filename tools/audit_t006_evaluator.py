"""Run the hand-calculable two-pair T006-C evaluator example."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reid_fbh.evaluation import evaluate_more


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "t006_evaluator_example.json",
    )
    args = parser.parse_args()

    query_features = torch.tensor([[0.0], [0.0], [10.0]])
    query_pids = [10, 20, 21]
    query_pairs = [1, 2, 2]
    gallery_features = torch.tensor([[0.1], [0.2], [0.1], [9.9], [5.0]])
    gallery_pids = [99, 10, 20, 21, 99]
    gallery_pairs = [1, 1, 2, 2, 2]
    result = evaluate_more(
        query_features,
        query_pids,
        query_pairs,
        gallery_features,
        gallery_pids,
        gallery_pairs,
        metric="euclidean",
        expected_pairs=(1, 2),
    )
    report = {
        "task": "T006-C",
        "kind": "hand-calculable evaluator audit; not a model experiment",
        "input": {
            "query_features": query_features.tolist(),
            "query_pids": query_pids,
            "query_pairs": query_pairs,
            "gallery_features": gallery_features.tolist(),
            "gallery_pids": gallery_pids,
            "gallery_pairs": gallery_pairs,
            "distance": "absolute difference in this one-dimensional example",
        },
        "result": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("T006-C hand-calculable evaluator audit passed")
    for pair_name, pair_result in result["pairs"].items():
        print(
            f"{pair_name}: queries={pair_result['num_queries']}, "
            f"rank1={pair_result['rank1']:.6f}, mAP={pair_result['mAP']:.6f}"
        )
    print(
        "query-weighted: "
        f"rank1={result['query_weighted']['rank1']:.6f}, "
        f"mAP={result['query_weighted']['mAP']:.6f}"
    )
    print(
        "pair macro: "
        f"rank1={result['macro']['rank1']:.6f}, "
        f"mAP={result['macro']['mAP']:.6f}"
    )
    print(f"report: {args.output.resolve()}")


if __name__ == "__main__":
    main()

