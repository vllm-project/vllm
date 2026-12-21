# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch-scoped mappings of HiSparse host KV across local DP replicas."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch

from vllm.config.utils import normalize_value
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import (
    KVCacheBlockSpan,
    KVCacheConfig,
    KVCacheLayout,
    MLAAttentionSpec,
)

if TYPE_CHECKING:
    from vllm.v1.hisparse.backend import HiSparseBackend
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion


@dataclass(frozen=True, slots=True)
class HiSparseHostPoolSession:
    """Private launch directory and original DP coordinates.

    The launcher supplies unique ranks before per-engine DP normalization.
    Only the directory and size are shared across ranks.
    """

    directory: str
    dp_rank: int
    dp_size: int

    def __post_init__(self) -> None:
        if self.dp_size < 2 or not 0 <= self.dp_rank < self.dp_size:
            raise ValueError("Invalid local DP coordinates for HiSparse host sharing")
        if not os.path.isabs(self.directory):
            raise ValueError("HiSparse requires an absolute session directory")


@dataclass(frozen=True, slots=True)
class HiSparseHostLayout:
    """Host-only geometry. Device and hot cache sizes can change after profiling."""

    num_blocks: int
    storage_bytes: int
    view_bytes: int
    segments: tuple[KVCacheBlockSpan, ...]
    layout_key: bytes
    layer_spans: tuple[tuple[str, tuple[KVCacheBlockSpan, ...]], ...] = ()

    @classmethod
    def from_config(
        cls,
        config: KVCacheConfig,
        view_bytes: int,
        segments: tuple[KVCacheBlockSpan, ...],
        layer_spans: dict[str, tuple[KVCacheBlockSpan, ...]],
        *,
        layout: KVCacheLayout,
        kernel_block_size: int,
    ) -> HiSparseHostLayout:
        (group_id,) = config.host_group_ids
        group = config.kv_cache_groups[group_id]
        pool = config.block_pool_ids[group_id]
        blocks = config.hisparse_host_num_blocks
        stride = config.hisparse_host_block_stride
        if blocks is None or stride is None or stride <= 0:
            raise ValueError("Invalid HiSparse host pool capacity")
        # The existing TP=1 planner need not page-align its final byte.
        # Only round the mapping, never the actual slots or the KV view.
        if view_bytes > blocks * stride:
            raise ValueError("HiSparse host view exceeds the planned pool")
        storage_bytes = round_up(blocks * stride, mmap.PAGESIZE)
        layers = []
        host_spans = []
        for name, spec in sorted(group.kv_cache_specs.items()):
            if not isinstance(spec, MLAAttentionSpec):
                raise ValueError("DP host sharing requires replicated MLA pages")
            spans = layer_spans[name]
            if not spans or any(
                s.pool != pool
                or s.offset < 0
                or not 0 < s.length <= s.block_stride
                or s.offset + (blocks - 1) * s.block_stride + s.length > view_bytes
                for s in spans
            ):
                raise ValueError(f"Invalid HiSparse host page range for {name}")
            # Preserve backend-specific storage fields (e.g. quantization
            # scales), excluding only indexer scheduling and scratch space.
            fields = asdict(spec)
            fields.pop("topk_buffer_width", None)
            fields.pop("is_index_group_leader", None)
            host_spans.append((name, spans))
            layers.append((name, type(spec), fields, spans))
        # Byte ranges alone cannot distinguish head/token order or how padding
        # is distributed when a scheduler block spans multiple kernel blocks.
        geometry = (layout.name, kernel_block_size, stride, layers)
        key = hashlib.sha256(json.dumps(normalize_value(geometry)).encode()).digest()
        host_segments = tuple(s for s in segments if s.pool == pool)
        return cls(
            blocks, storage_bytes, view_bytes, host_segments, key, tuple(host_spans)
        )

    def __post_init__(self) -> None:
        if self.num_blocks < 2 or not 0 < self.view_bytes <= self.storage_bytes:
            raise ValueError("Invalid HiSparse host pool size")
        # Registration ranges must cover whole, contiguous host block slots.
        end = 0
        for s in self.segments:
            if s.offset != end or s.length != s.block_stride or s.length <= 0:
                raise ValueError("Invalid HiSparse host segments")
            end += self.num_blocks * s.block_stride
        if end != self.view_bytes:
            raise ValueError("HiSparse host segments do not cover the view")


class HiSparseHostMapping(Protocol):
    """Process-local owner of a device-readable mapping. Drain users before close."""

    @property
    def registered(self) -> torch.Tensor:
        """Contiguous 1-D CPU int8 tensor covering at least storage_bytes."""
        ...

    @property
    def registration_tensors(self) -> tuple[torch.Tensor, ...]:
        """Actual registered ranges covering the live KV view, in byte order."""
        ...

    def close(self) -> None: ...


def _open_region(
    session: HiSparseHostPoolSession,
    layout: HiSparseHostLayout,
    backend: HiSparseBackend,
) -> SharedOffloadRegion:
    import fcntl

    from vllm.v1.hisparse.runtime import check_hisparse_host_memory
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    if layout.storage_bytes % mmap.PAGESIZE:
        raise ValueError("HiSparse shared storage must be page aligned")
    directory = Path(session.directory)
    path = directory / "main_kv.mmap"

    # Keep the key out of the filename: incompatible peers must meet and fail.
    def describe(stat: os.stat_result) -> bytes:
        if stat.st_size != layout.storage_bytes:
            raise ValueError("HiSparse host backing size mismatch")
        return json.dumps(
            (
                "hisparse-main-kv-v1",
                session.dp_size,
                type(backend).__module__,
                type(backend).__qualname__,
                layout.num_blocks,
                layout.storage_bytes,
                layout.view_bytes,
                layout.segments,
                layout.layout_key.hex(),
                stat.st_dev,
                stat.st_ino,
            )
        ).encode()

    with (directory / "main_kv.layout").open("a+b", buffering=0) as manifest:
        fcntl.flock(manifest, fcntl.LOCK_EX)
        manifest.seek(0)
        published = manifest.read()
        if bool(published) != path.exists():
            raise RuntimeError("Incomplete HiSparse shared host pool")
        if published and published != describe(path.stat()):
            raise ValueError("HiSparse host layout or backing mismatch")
        region = SharedOffloadRegion(
            engine_id="",
            mmap_path=str(path),
            num_chunks=1,
            rank=None,
            kv_bytes_per_chunk=layout.storage_bytes,
            cpu_page_size=layout.storage_bytes,
            creator_memory_check=check_hisparse_host_memory,
            unlink_owner=False,
            join_only=bool(published),
            # Registration touches the pages outside the launch lock. Never
            # write through an existing mapping when a late worker joins.
            populate=False,
        )
        try:
            assert region.fd is not None
            actual = describe(os.fstat(region.fd))
            if not published:
                if manifest.write(actual) != len(actual):
                    raise OSError("Incomplete HiSparse host layout write")
            elif published != actual:
                raise RuntimeError("HiSparse host backing changed while attaching")
        except BaseException:
            if published:
                region.cleanup()
            else:
                # Keep the lock inode stable for waiters. Only the creator
                # can remove the unpublished backing while holding this lock.
                try:
                    manifest.truncate(0)
                finally:
                    region.abort_startup_cleanup()
            raise
    return region


class _MmapHostMapping:
    def __init__(self, region: SharedOffloadRegion, backend: HiSparseBackend) -> None:
        self.region: SharedOffloadRegion | None = region
        self.backend = backend
        self.pinned: list[torch.Tensor] = []

    @property
    def registered(self) -> torch.Tensor:
        if self.region is None:
            raise RuntimeError("HiSparse host mapping is closed")
        return self.region.base_tensor

    @property
    def registration_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(self.pinned)

    def close(self) -> None:
        if self.region is None:
            return
        while self.pinned:
            self.backend.unpin_tensor(self.pinned[-1])
            self.pinned.pop()
        self.region.cleanup()
        self.region = None


class HostMappingCleanupError(RuntimeError):
    """Keep a failed registration rollback with the caller that owns the pool."""

    def __init__(self, mapping: HiSparseHostMapping, error: BaseException) -> None:
        super().__init__(f"HiSparse registration rollback failed: {error}")
        self.mapping = mapping


def open_mmap_host_pool(
    session: HiSparseHostPoolSession,
    layout: HiSparseHostLayout,
    *,
    backend: HiSparseBackend,
    registration_ranges: tuple[tuple[int, int], ...] | None = None,
) -> HiSparseHostMapping:
    """Map common bytes once per worker. Only the launcher removes the files."""
    mapping = _MmapHostMapping(_open_region(session, layout, backend), backend)
    try:
        if registration_ranges is None:
            # Backends may attach a device registration to the exact tensor.
            backend.pin_tensor(mapping.registered)
            mapping.pinned.append(mapping.registered)
        else:
            cursor = 0
            for start, end in registration_ranges:
                if start != cursor or not start < end <= layout.storage_bytes:
                    raise ValueError("Invalid HiSparse host registration range")
                tensor = mapping.registered[start:end]
                backend.pin_tensor(tensor)
                mapping.pinned.append(tensor)
                cursor = end
            if cursor < layout.view_bytes:
                raise ValueError("Incomplete HiSparse host registration")
    except BaseException:
        try:
            mapping.close()
        except BaseException as error:
            raise HostMappingCleanupError(mapping, error) from error
        raise
    return mapping
