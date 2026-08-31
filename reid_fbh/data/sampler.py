"""Deterministic identity-balanced PK batch sampling."""

from __future__ import annotations

import collections
import random
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class PKBatchSampler(Sampler[list[int]]):
    """Yield batches containing P identities and K images per identity."""

    def __init__(
        self,
        pids: Sequence[int],
        identities_per_batch: int,
        instances_per_identity: int,
        *,
        seed: int = 42,
    ) -> None:
        if identities_per_batch < 2:
            raise ValueError("identities_per_batch must be at least 2 for triplet training")
        if instances_per_identity < 2:
            raise ValueError("instances_per_identity must be at least 2 for positive pairs")
        self.identities_per_batch = identities_per_batch
        self.instances_per_identity = instances_per_identity
        self.seed = seed
        self.epoch = 0
        grouped: dict[int, list[int]] = collections.defaultdict(list)
        for index, pid in enumerate(pids):
            grouped[int(pid)].append(index)
        if len(grouped) < identities_per_batch:
            raise ValueError(
                f"need at least {identities_per_batch} identities, got {len(grouped)}"
            )
        self.index_by_pid = {pid: tuple(indices) for pid, indices in grouped.items()}

    def set_epoch(self, epoch: int) -> None:
        """Change the deterministic draw while keeping runs reproducible."""
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def _build_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        chunks_by_pid: dict[int, list[list[int]]] = {}
        for pid in sorted(self.index_by_pid):
            source = list(self.index_by_pid[pid])
            indices = source.copy()
            rng.shuffle(indices)
            remainder = len(indices) % self.instances_per_identity
            if remainder:
                indices.extend(
                    rng.choices(source, k=self.instances_per_identity - remainder)
                )
            if len(indices) < self.instances_per_identity:
                indices.extend(
                    rng.choices(source, k=self.instances_per_identity - len(indices))
                )
            chunks = [
                indices[start : start + self.instances_per_identity]
                for start in range(0, len(indices), self.instances_per_identity)
            ]
            rng.shuffle(chunks)
            chunks_by_pid[pid] = chunks

        available = sorted(chunks_by_pid)
        batches: list[list[int]] = []
        while len(available) >= self.identities_per_batch:
            selected = rng.sample(available, self.identities_per_batch)
            batch: list[int] = []
            for pid in selected:
                batch.extend(chunks_by_pid[pid].pop())
                if not chunks_by_pid[pid]:
                    available.remove(pid)
            batches.append(batch)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        return len(self._build_batches())

