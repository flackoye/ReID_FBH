"""A→B, within-pair evaluation for the frozen MoRe v2 protocol."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def _as_vector(values: Sequence[int] | torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.int64).cpu()
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {tuple(tensor.shape)}")
    return tensor


def _distance_matrix(query: torch.Tensor, gallery: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == "euclidean":
        return torch.cdist(query, gallery, p=2)
    if metric == "cosine":
        query = F.normalize(query, p=2, dim=1)
        gallery = F.normalize(gallery, p=2, dim=1)
        return 1.0 - query @ gallery.t()
    raise ValueError(f"unsupported metric {metric!r}; expected 'euclidean' or 'cosine'")


def evaluate_more(
    query_features: torch.Tensor,
    query_pids: Sequence[int] | torch.Tensor,
    query_pairs: Sequence[int] | torch.Tensor,
    gallery_features: torch.Tensor,
    gallery_pids: Sequence[int] | torch.Tensor,
    gallery_pairs: Sequence[int] | torch.Tensor,
    *,
    metric: str = "cosine",
    expected_pairs: Sequence[int] = tuple(range(1, 7)),
) -> dict:
    """Evaluate each pair independently and expose both required aggregations."""
    query_features = torch.as_tensor(query_features, dtype=torch.float32).detach().cpu()
    gallery_features = torch.as_tensor(gallery_features, dtype=torch.float32).detach().cpu()
    query_pids = _as_vector(query_pids, "query_pids")
    query_pairs = _as_vector(query_pairs, "query_pairs")
    gallery_pids = _as_vector(gallery_pids, "gallery_pids")
    gallery_pairs = _as_vector(gallery_pairs, "gallery_pairs")

    if query_features.ndim != 2 or gallery_features.ndim != 2:
        raise ValueError("query_features and gallery_features must have shape [N, D]")
    if len(query_features) == 0 or len(gallery_features) == 0:
        raise ValueError("query and gallery features must both be non-empty")
    if query_features.shape[1] != gallery_features.shape[1]:
        raise ValueError("query and gallery feature dimensions differ")
    if len(query_features) != len(query_pids) or len(query_pids) != len(query_pairs):
        raise ValueError("query features, PIDs, and pair IDs are not aligned")
    if len(gallery_features) != len(gallery_pids) or len(gallery_pids) != len(gallery_pairs):
        raise ValueError("gallery features, PIDs, and pair IDs are not aligned")
    if not torch.isfinite(query_features).all() or not torch.isfinite(gallery_features).all():
        raise ValueError("features contain NaN or Inf")

    query_pair_set = set(query_pairs.tolist())
    gallery_pair_set = set(gallery_pairs.tolist())
    expected_pair_set = {int(pair_id) for pair_id in expected_pairs}
    if not expected_pair_set:
        raise ValueError("expected_pairs must not be empty")
    if query_pair_set != expected_pair_set:
        raise ValueError(
            f"query pair coverage {sorted(query_pair_set)} != "
            f"expected {sorted(expected_pair_set)}"
        )
    missing_gallery_pairs = sorted(query_pair_set - gallery_pair_set)
    if missing_gallery_pairs:
        raise ValueError(f"query pairs without gallery: {missing_gallery_pairs}")

    pair_results: dict[str, dict] = {}
    all_rank1: list[float] = []
    all_ap: list[float] = []
    for pair_id in sorted(query_pair_set):
        query_indices = torch.nonzero(query_pairs == pair_id, as_tuple=False).flatten()
        gallery_indices = torch.nonzero(gallery_pairs == pair_id, as_tuple=False).flatten()
        pair_query_features = query_features[query_indices]
        pair_gallery_features = gallery_features[gallery_indices]
        pair_gallery_pids = gallery_pids[gallery_indices]
        distances = _distance_matrix(pair_query_features, pair_gallery_features, metric)
        query_results: list[dict] = []

        for local_index, global_query_index in enumerate(query_indices.tolist()):
            pid = int(query_pids[global_query_index])
            order = torch.argsort(distances[local_index], stable=True)
            matches = pair_gallery_pids[order] == pid
            positive_positions = torch.nonzero(matches, as_tuple=False).flatten()
            if len(positive_positions) == 0:
                raise ValueError(
                    f"pair{pair_id:02d} query index {global_query_index} PID {pid} "
                    "has no gallery positive"
                )
            positive_ranks = positive_positions + 1
            precisions = torch.arange(1, len(positive_ranks) + 1, dtype=torch.float32)
            precisions = precisions / positive_ranks.to(torch.float32)
            ap = float(precisions.mean())
            rank1 = float(bool(matches[0]))
            all_ap.append(ap)
            all_rank1.append(rank1)
            query_results.append(
                {
                    "query_index": global_query_index,
                    "pid": pid,
                    "rank1": rank1,
                    "ap": ap,
                    "positive_ranks": positive_ranks.tolist(),
                }
            )

        pair_rank1 = sum(item["rank1"] for item in query_results) / len(query_results)
        pair_map = sum(item["ap"] for item in query_results) / len(query_results)
        pair_results[f"pair{pair_id:02d}"] = {
            "num_queries": len(query_indices),
            "num_gallery": len(gallery_indices),
            "rank1": pair_rank1,
            "mAP": pair_map,
            "queries": query_results,
        }

    macro_rank1 = sum(item["rank1"] for item in pair_results.values()) / len(pair_results)
    macro_map = sum(item["mAP"] for item in pair_results.values()) / len(pair_results)
    return {
        "metric": metric,
        "expected_pairs": sorted(expected_pair_set),
        "pairs": pair_results,
        "query_weighted": {
            "num_queries": len(all_rank1),
            "rank1": sum(all_rank1) / len(all_rank1),
            "mAP": sum(all_ap) / len(all_ap),
        },
        "macro": {
            "num_pairs": len(pair_results),
            "rank1": macro_rank1,
            "mAP": macro_map,
        },
    }
