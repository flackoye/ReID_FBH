"""Pure helpers that freeze the scope of the T006-D S001 smoke check."""

from __future__ import annotations

import collections
from collections.abc import Sequence


def validate_t006_smoke_config(cfg) -> dict:
    """Reject changes that would turn S001 into a different model or protocol."""
    checks = {
        "model_is_transformer": cfg.MODEL.NAME == "transformer",
        "transformer_is_deit_small": (
            cfg.MODEL.TRANSFORMER_TYPE == "deit_small_patch16_224_TransReID"
        ),
        "train_size_is_256x128": list(cfg.INPUT.SIZE_TRAIN) == [256, 128],
        "test_size_is_256x128": list(cfg.INPUT.SIZE_TEST) == [256, 128],
        "stride_is_16x16": list(cfg.MODEL.STRIDE_SIZE) == [16, 16],
        "imagenet_pretraining_selected": cfg.MODEL.PRETRAIN_CHOICE == "imagenet",
        "bnneck_selected": cfg.MODEL.NECK == "bnneck",
        "jpm_disabled": not bool(cfg.MODEL.JPM),
        "sie_camera_disabled": not bool(cfg.MODEL.SIE_CAMERA),
        "sie_view_disabled": not bool(cfg.MODEL.SIE_VIEW),
        "reranking_disabled": not bool(cfg.TEST.RE_RANKING),
        "softmax_id_loss": cfg.MODEL.ID_LOSS_TYPE == "softmax",
        "label_smoothing_enabled": cfg.MODEL.IF_LABELSMOOTH == "on",
        "triplet_enabled": cfg.MODEL.METRIC_LOSS_TYPE == "triplet",
        "softmax_triplet_sampler": cfg.DATALOADER.SAMPLER == "softmax_triplet",
        "optimizer_is_adam": cfg.SOLVER.OPTIMIZER_NAME == "Adam",
        "smoke_batch_is_four": int(cfg.SOLVER.IMS_PER_BATCH) == 4,
        "instances_per_identity_is_two": int(cfg.DATALOADER.NUM_INSTANCE) == 2,
        "pk_has_positive": int(cfg.DATALOADER.NUM_INSTANCE) >= 2,
        "batch_divides_into_k": (
            int(cfg.SOLVER.IMS_PER_BATCH) % int(cfg.DATALOADER.NUM_INSTANCE) == 0
        ),
        "pk_has_negative": (
            int(cfg.SOLVER.IMS_PER_BATCH) // int(cfg.DATALOADER.NUM_INSTANCE) >= 2
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"T006-D frozen configuration checks failed: {failed}")
    return checks


def select_dev_smoke_indices(
    query_records: Sequence,
    gallery_records: Sequence,
    *,
    expected_pairs: Sequence[int] = tuple(range(1, 7)),
    identities_per_pair: int = 2,
    images_per_side: int = 2,
) -> dict:
    """Select shared PIDs per pair and a small deterministic A/B subset."""
    if identities_per_pair < 2:
        raise ValueError("identities_per_pair must be at least 2 for real ranking")
    if images_per_side < 1:
        raise ValueError("images_per_side must be positive")

    def group(records: Sequence) -> dict[int, dict[int, list[int]]]:
        grouped: dict[int, dict[int, list[int]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        for index, record in enumerate(records):
            grouped[int(record.pair_id)][int(record.original_pid)].append(index)
        return grouped

    query_by_pair = group(query_records)
    gallery_by_pair = group(gallery_records)
    query_indices: list[int] = []
    gallery_indices: list[int] = []
    selections: dict[str, dict] = {}
    for pair_id in expected_pairs:
        shared_pids = sorted(
            set(query_by_pair[int(pair_id)]) & set(gallery_by_pair[int(pair_id)])
        )
        if len(shared_pids) < identities_per_pair:
            raise ValueError(
                f"pair{int(pair_id):02d} has {len(shared_pids)} shared dev PIDs; "
                f"need {identities_per_pair}"
            )
        selected_pids = shared_pids[:identities_per_pair]
        identity_counts = {}
        for pid in selected_pids:
            selected_query = query_by_pair[int(pair_id)][pid][:images_per_side]
            selected_gallery = gallery_by_pair[int(pair_id)][pid][:images_per_side]
            query_indices.extend(selected_query)
            gallery_indices.extend(selected_gallery)
            identity_counts[str(pid)] = {
                "query_images": len(selected_query),
                "gallery_images": len(selected_gallery),
            }
        selections[f"pair{int(pair_id):02d}"] = {
            "pids": selected_pids,
            "identities": identity_counts,
            "query_images": sum(item["query_images"] for item in identity_counts.values()),
            "gallery_images": sum(
                item["gallery_images"] for item in identity_counts.values()
            ),
        }
    return {
        "query_indices": query_indices,
        "gallery_indices": gallery_indices,
        "pairs": selections,
    }
