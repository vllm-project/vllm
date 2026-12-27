# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker mappings for a single CPU cache shared by local DP replicas."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch

from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
)
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.shared_offload_region import SHM_PATH, SharedOffloadRegion
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker


@dataclass(frozen=True, slots=True)
class DPKeySpace:
    """Model revision and actual block hash settings reported by each engine."""

    model_revision: str
    hash_algorithm: str
    hash_seed: str


class _PageRef(NamedTuple):
    tensor_idx: int
    page_size_bytes: int


@dataclass(frozen=True, slots=True)
class DPRegionLayout:
    """Worker-reported facts needed to interpret a chunk, without device tensors."""

    key_space: DPKeySpace
    model: OffloadingModelConfig
    cache: OffloadingCacheConfig
    groups: tuple[OffloadingGroupConfig, ...]
    kv_cache_layout: str
    # Splitting a page can change head offsets without changing its byte size.
    kernel_block_sizes: tuple[int, ...]
    # Tensor order fixes offsets within a chunk. Group refs select the bytes copied.
    page_sizes: tuple[int, ...]
    group_refs: tuple[tuple[_PageRef, ...], ...]

    @classmethod
    def from_worker(
        cls,
        config: OffloadingConfig,
        kv_caches: CanonicalKVCaches,
        key_space: DPKeySpace,
    ) -> "DPRegionLayout":
        parallel = config.parallel
        if parallel.world_size != 1 or parallel.tp_size != 1 or parallel.dcp_size != 1:
            raise ValueError("A shared DP region requires one worker per replica")
        if config.canonical_layout or not config.kv_cache_layout:
            raise ValueError("A shared DP region requires a known direct KV layout")
        if not (config.model.name and config.model.dtype and key_space.model_revision):
            raise ValueError("A shared DP region requires a model, dtype and revision")
        if not key_space.hash_algorithm or not key_space.hash_seed:
            raise ValueError("A shared DP region requires a hash algorithm and seed")
        if config.cache.tokens_per_hash < 1 or config.cache.blocks_per_chunk < 1:
            raise ValueError("Expected positive hash and chunk sizes")
        if not config.groups or any(
            group.sliding_window_size_in_chunks is not None for group in config.groups
        ):
            raise ValueError("Only full attention is supported for shared DP regions")
        sizes = kv_caches.kernel_block_sizes
        if len(sizes) != len(config.groups) or any(
            size <= 0 or group.tokens_per_block % size != 0
            for group, size in zip(config.groups, sizes, strict=True)
        ):
            raise ValueError(f"Invalid kernel block sizes for DP region: {sizes}")
        # Device block counts and row padding may differ between replicas.
        for page in kv_caches.tensors:
            tensor = page.tensor
            if (
                tensor.dtype != torch.int8
                or tensor.ndim != 2
                or tensor.shape[1] != page.page_size_bytes
                or tensor.stride(1) != 1
                or tensor.stride(0) < page.page_size_bytes
            ):
                raise ValueError("Expected one contiguous byte row per KV block")
        pages = tuple(t.page_size_bytes for t in kv_caches.tensors)
        if (
            not pages
            or min(pages) <= 0
            or sum(pages) != config.worker_kv_bytes_per_block
        ):
            raise ValueError("Worker page sizes do not match the configured block size")
        if len(kv_caches.group_data_refs) != len(config.groups):
            raise ValueError("Worker KV groups do not match the configured groups")
        refs = []
        for group in kv_caches.group_data_refs:
            if not group or any(
                not 0 <= ref.tensor_idx < len(pages)
                or not 0 < ref.page_size_bytes <= pages[ref.tensor_idx]
                for ref in group
            ):
                raise ValueError("Invalid worker KV page reference")
            refs.append(tuple(_PageRef(r.tensor_idx, r.page_size_bytes) for r in group))
        return cls(
            key_space,
            config.model,
            config.cache,
            config.groups,
            config.kv_cache_layout,
            sizes,
            pages,
            tuple(refs),
        )


@dataclass(frozen=True, slots=True)
class DPRegion:
    """Launch-scoped descriptor passed to trusted workers during startup."""

    path: str
    # Engine IDs in DP rank order.
    engine_ids: tuple[str, ...]
    layout: DPRegionLayout
    num_chunks: int

    def _map(self, runtime: DeviceRuntime | None = None) -> SharedOffloadRegion:
        page = sum(self.layout.page_sizes) * self.layout.cache.blocks_per_chunk
        # Only the launcher creates and populates the file. Every replica sees
        # the same whole row, even when its local engine ID is different.
        return SharedOffloadRegion(
            engine_id="",
            mmap_path=self.path,
            num_chunks=self.num_chunks,
            rank=0 if runtime is not None else None,
            kv_bytes_per_chunk=round_up(page, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT),
            cpu_page_size=page,
            unlink_owner=False,
            join_only=runtime is not None,
            populate=runtime is None,
            registrar=runtime,
        )

    def create_worker(
        self,
        config: OffloadingConfig,
        kv_caches: CanonicalKVCaches,
        key_space: DPKeySpace,
        runtime: DeviceRuntime,
    ) -> CPUOffloadingWorker:
        """Attach one replica. All slot assignments must come from one manager."""
        rank = config.parallel.data_parallel_index
        # Independent dense replicas report size one but keep their DP index.
        if (
            config.parallel.data_parallel_size not in (1, len(self.engine_ids))
            or not 0 <= rank < len(self.engine_ids)
            or self.engine_ids[rank] != config.engine_id
        ):
            raise ValueError(
                f"Engine {config.engine_id!r} is not the member at DP rank {rank}"
            )
        if not (
            runtime.capabilities.cpu_offload and runtime.capabilities.shared_region
        ):
            raise ValueError("The device runtime must support shared CPU regions")
        if DPRegionLayout.from_worker(config, kv_caches, key_space) != self.layout:
            raise ValueError("Worker layout or key space does not match the DP region")
        endpoint = LocalCPUEndpoint(
            kv_caches=kv_caches,
            blocks_per_chunk=self.layout.cache.blocks_per_chunk,
            num_cpu_chunks=self.num_chunks,
            mmap_region=self._map(runtime),
            runtime=runtime,
        )
        try:
            return CPUOffloadingWorker(endpoint)
        except Exception:
            endpoint.abort_startup_cleanup()
            raise

    @classmethod
    @contextmanager
    def create(
        cls, layout: DPRegionLayout, engine_ids: tuple[str, ...], num_chunks: int
    ) -> Generator["DPRegion", None, None]:
        """Keep the path until all workers attach or startup fails.

        Existing worker mappings survive unlink. The last worker to release
        its mapping frees the pages, independently of launcher lifetime.
        """
        if num_chunks <= 0:
            raise ValueError(f"num_chunks must be positive, got {num_chunks}")
        if (
            len(engine_ids) < 2
            or len(set(engine_ids)) != len(engine_ids)
            or not all(engine_ids)
        ):
            raise ValueError("Expected distinct engine IDs for at least two replicas")
        with TemporaryDirectory(dir=SHM_PATH, prefix="vllm_dp_") as root:
            region = cls(os.path.join(root, "kv"), engine_ids, layout, num_chunks)
            region._map().cleanup()
            yield region
