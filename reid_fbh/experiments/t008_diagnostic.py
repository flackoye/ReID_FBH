"""Paired query-level statistics for the T008 controlled diagnostic."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch


def ordered_query_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Return evaluator query rows in stable global-query order."""
    rows = []
    for pair_name, pair_result in metrics["pairs"].items():
        for query in pair_result["queries"]:
            rows.append(
                {
                    "query_index": int(query["query_index"]),
                    "pair": pair_name,
                    "pid": int(query["pid"]),
                    "rank1": float(query["rank1"]),
                    "ap": float(query["ap"]),
                }
            )
    rows.sort(key=lambda row: row["query_index"])
    actual = [row["query_index"] for row in rows]
    expected = list(range(len(rows)))
    if actual != expected:
        raise ValueError("query rows are missing, duplicated, or not zero-based")
    if not all(math.isfinite(row["ap"]) for row in rows):
        raise ValueError("query AP values must be finite")
    return rows


def paired_ap_differences(
    reference_metrics: dict[str, Any],
    comparison_metrics: dict[str, Any],
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Align two evaluations and compute reference AP minus comparison AP."""
    reference = ordered_query_rows(reference_metrics)
    comparison = ordered_query_rows(comparison_metrics)
    if len(reference) != len(comparison):
        raise ValueError("paired evaluations contain different query counts")
    rows = []
    differences = []
    for left, right in zip(reference, comparison):
        identity_left = (left["query_index"], left["pair"], left["pid"])
        identity_right = (right["query_index"], right["pair"], right["pid"])
        if identity_left != identity_right:
            raise ValueError("paired evaluations do not align by query, pair, and PID")
        difference = left["ap"] - right["ap"]
        differences.append(difference)
        rows.append(
            {
                "query_index": left["query_index"],
                "pair": left["pair"],
                "pid": left["pid"],
                "reference_ap": left["ap"],
                "comparison_ap": right["ap"],
                "difference": difference,
            }
        )
    return rows, torch.tensor(differences, dtype=torch.float64)


def paired_bootstrap_mean(
    differences: Sequence[float] | torch.Tensor,
    *,
    seed: int,
    resamples: int = 10_000,
    confidence: float = 0.95,
    draw_batch_size: int = 256,
) -> dict[str, float | int]:
    """Estimate a percentile interval for a paired mean difference."""
    values = torch.as_tensor(differences, dtype=torch.float64).flatten().cpu()
    if values.numel() == 0:
        raise ValueError("paired differences must be non-empty")
    if not torch.isfinite(values).all():
        raise ValueError("paired differences must be finite")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if draw_batch_size <= 0:
        raise ValueError("draw_batch_size must be positive")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    estimates = []
    remaining = resamples
    while remaining:
        current = min(draw_batch_size, remaining)
        indices = torch.randint(
            values.numel(),
            (current, values.numel()),
            generator=generator,
        )
        estimates.append(values[indices].mean(dim=1))
        remaining -= current
    distribution = torch.cat(estimates)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = torch.quantile(
        distribution,
        torch.tensor([alpha, 1.0 - alpha], dtype=torch.float64),
    )
    return {
        "samples": int(values.numel()),
        "resamples": int(resamples),
        "seed": int(seed),
        "confidence": float(confidence),
        "mean": float(values.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }


def per_pair_means(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["pair"]), []).append(float(row["difference"]))
    return {
        pair: {
            "queries": len(values),
            "mean_difference": sum(values) / len(values),
        }
        for pair, values in sorted(grouped.items())
    }
