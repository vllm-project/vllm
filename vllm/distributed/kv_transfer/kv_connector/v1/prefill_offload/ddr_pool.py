# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host DDR block pool index (scheduler) and UVA/pinned storage pool (worker)."""

from __future__ import annotations

import contextlib
import mmap
import sys
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    SparseCacheRole,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.config import (
        PrefillOffloadConfig,
    )

logger = init_logger(__name__)

_CACHELINE_ALIGNMENT_BYTES = 64


class OffloadGroupRole(StrEnum):
    """Semantic role of an offloaded KV cache group."""

    MAIN = "main"
    INDEXER = "indexer"
    SLIDING_WINDOW = "sliding_window"


@dataclass(frozen=True, slots=True)
class LayerLayoutSpec:
    """Byte-level page layout of one transferable attention/indexer layer."""

    layer_name: str
    group_id: int
    block_size: int
    tokens_per_state: int
    num_heads: int
    num_states: int
    state_content_size_bytes: int
    unpadded_page_size_bytes: int
    page_size_bytes: int
    block_stride_alignment: int
    ddr_block_stride_bytes: int
    role: OffloadGroupRole = OffloadGroupRole.MAIN
    is_circular: bool = False
    split_scale_bytes: int = 0


@dataclass(frozen=True, slots=True)
class OffloadGroupSpec:
    """Metadata for a single transferable KV cache group."""

    group_id: int
    role: OffloadGroupRole
    block_size: int
    tp_replicated: bool
    sliding_window: int | None
    prefix_cacheable: bool
    layers: dict[str, LayerLayoutSpec]
    is_circular: bool = False

    @property
    def bytes_per_ddr_block(self) -> int:
        return sum(layer.ddr_block_stride_bytes for layer in self.layers.values())

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(self.layers.keys())


def classify_layer_role(
    layer_name: str,
    spec: Any,
    manager_cls: type,
    group_role: Any = None,
) -> OffloadGroupRole:
    """Classify an individual KV cache layer into `MAIN`, `INDEXER`, or
    `SLIDING_WINDOW`.
    """
    # `SlidingWindowManager` and `CircularBufferManager` always obey bounded-window /
    # ring semantics regardless of `.indexer` naming or `SparseCacheRole.INDEXER`.
    if issubclass(manager_cls, (SlidingWindowManager, CircularBufferManager)):
        return OffloadGroupRole.SLIDING_WINDOW
    if group_role == KVCacheGroupRole.HISPARSE_INDEXER:
        return OffloadGroupRole.INDEXER
    if getattr(spec, "cache_role", None) == SparseCacheRole.INDEXER:
        return OffloadGroupRole.INDEXER
    if (
        ".indexer" in layer_name
        or "_indexer." in layer_name
        or layer_name.endswith(("indexer_cache", "index_cache", "sparse_summary_cache"))
    ):
        return OffloadGroupRole.INDEXER
    return OffloadGroupRole.MAIN


def _classify_group_role(
    group: Any, layer_roles: Sequence[OffloadGroupRole]
) -> OffloadGroupRole:
    if issubclass(group.manager_cls, (SlidingWindowManager, CircularBufferManager)):
        return OffloadGroupRole.SLIDING_WINDOW
    if layer_roles and all(r == OffloadGroupRole.INDEXER for r in layer_roles):
        return OffloadGroupRole.INDEXER
    if group.role == KVCacheGroupRole.HISPARSE_INDEXER:
        return OffloadGroupRole.INDEXER
    return OffloadGroupRole.MAIN


def inspect_offload_groups(
    kv_cache_config: KVCacheConfig,
    shared_kv_layers: Mapping[str, str] | None = None,
) -> tuple[list[OffloadGroupSpec], bool]:
    """Extract transferable paged attention/indexer groups from `KVCacheConfig`.

    Recurrent `MambaSpec` groups (e.g. KDA / GDN layers in hybrid models) have
    no token-indexed KV page table and stay resident in HBM; when present,
    `has_unoffloaded_stateful_groups` is returned as True so cross-request
    external prefix hits do not advance past local recurrent state.

    KV-sharing consumer aliases (injected on workers by
    `add_kv_sharing_layers_to_kv_cache_groups`) are excluded from `group.layers`
    so scheduler and workers agree on allocated DDR backing layout.
    """
    offload_groups: list[OffloadGroupSpec] = []
    has_unoffloaded_stateful_groups = False

    device_tensors = [
        t for t in kv_cache_config.kv_cache_tensors if not t.host_resident
    ]
    allocated_layers: set[str] | None = (
        {name for t in device_tensors for name in t.layers} if device_tensors else None
    )

    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if not group.enable_kv_transfer:
            continue
        if is_mamba_group(group):
            has_unoffloaded_stateful_groups = True
            continue
        if group.host_resident:
            continue

        distinct = group.distinct_specs
        if not all(isinstance(s, AttentionSpec) for s in distinct):
            has_unoffloaded_stateful_groups = True
            continue

        tp_replicated = bool(distinct) and all(
            isinstance(s, AttentionSpec) and s.max_tp_shards == 1 for s in distinct
        )

        is_circular_group = issubclass(group.manager_cls, CircularBufferManager)
        layers: dict[str, LayerLayoutSpec] = {}
        for layer_name, spec in group.kv_cache_specs.items():
            if shared_kv_layers and layer_name in shared_kv_layers:
                continue
            if allocated_layers is not None and layer_name not in allocated_layers:
                continue
            assert isinstance(spec, AttentionSpec)
            tps = int(spec.tokens_per_state)
            if tps <= 0 or spec.block_size % tps != 0:
                raise ValueError(
                    f"Unsupported tokens_per_state={spec.tokens_per_state!r} "
                    f"for block_size={spec.block_size} on layer {layer_name!r}."
                )
            stride_align = max(
                _CACHELINE_ALIGNMENT_BYTES, spec.get_block_stride_alignment()
            )
            ddr_stride = round_up(spec.page_size_bytes, stride_align)
            layer_role = classify_layer_role(
                layer_name, spec, group.manager_cls, group.role
            )
            split_scale = (
                8
                if getattr(spec, "model_version", None) == "deepseek_v4"
                and getattr(spec, "cache_dtype_str", None) == "fp8_ds_mla"
                and spec.num_heads == 1
                and spec.state_content_size_bytes > 8
                else 0
            )
            layers[layer_name] = LayerLayoutSpec(
                layer_name=layer_name,
                group_id=group_id,
                block_size=spec.block_size,
                tokens_per_state=tps,
                num_heads=spec.num_heads,
                num_states=spec.num_states,
                state_content_size_bytes=spec.state_content_size_bytes,
                unpadded_page_size_bytes=spec.unpadded_page_size_bytes,
                page_size_bytes=spec.page_size_bytes,
                block_stride_alignment=spec.get_block_stride_alignment(),
                ddr_block_stride_bytes=ddr_stride,
                role=layer_role,
                is_circular=is_circular_group,
                split_scale_bytes=split_scale,
            )

        role = _classify_group_role(group, [lyr.role for lyr in layers.values()])
        if is_circular_group:
            sliding_window = group.block_size
        elif role == OffloadGroupRole.SLIDING_WINDOW:
            sliding_window = group.sliding_window_reach
        else:
            sliding_window = None

        offload_groups.append(
            OffloadGroupSpec(
                group_id=group_id,
                role=role,
                block_size=group.block_size,
                tp_replicated=tp_replicated,
                sliding_window=sliding_window,
                prefix_cacheable=group.prefix_cacheable,
                layers=layers,
                is_circular=is_circular_group,
            )
        )

    return offload_groups, has_unoffloaded_stateful_groups


def resolve_num_ddr_blocks(
    config: PrefillOffloadConfig,
    groups: Sequence[OffloadGroupSpec],
) -> int:
    """Resolve uniform DDR block capacity per offloaded group."""
    if config.num_ddr_blocks is not None:
        return config.num_ddr_blocks
    total_bytes_per_block = sum(g.bytes_per_ddr_block for g in groups)
    if total_bytes_per_block <= 0:
        return 1
    derived = config.ddr_bytes_per_rank // total_bytes_per_block
    if derived <= 0:
        raise ValueError(
            f"ddr_bytes_per_rank ({config.ddr_bytes_per_rank} B) is smaller than "
            f"one full-layer DDR block ({total_bytes_per_block} B)."
        )
    return derived


class GroupDDRBlockAllocator:
    """LRU + pin-counted DDR block allocator for one KV cache group.

    Invariants:
    - A block with `pin_counts[b] > 0` is NEVER evicted.
    - A block with `pin_counts[b] == 0` is either in `lru_cached` (if hashed)
      or in `free_list` (if unhashed).
    """

    def __init__(self, group_id: int, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self.group_id = group_id
        self.num_blocks = num_blocks
        self.free_list: deque[int] = deque(range(num_blocks))
        # block_hash -> ddr_block_id for unpinned cached blocks (oldest first).
        self.lru_cached: OrderedDict[bytes, int] = OrderedDict()
        # block_hash -> ddr_block_id for ALL valid hashed blocks (pinned or unpinned).
        self.hash_to_block: dict[bytes, int] = {}
        self.block_to_hash: list[bytes | None] = [None] * num_blocks
        self.pin_counts: list[int] = [0] * num_blocks

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_list)

    @property
    def num_evictable_blocks(self) -> int:
        return len(self.lru_cached)

    @property
    def num_available_blocks(self) -> int:
        return len(self.free_list) + len(self.lru_cached)

    @property
    def num_pinned_blocks(self) -> int:
        return self.num_blocks - self.num_available_blocks

    def can_allocate(self, count: int) -> bool:
        return self.num_available_blocks >= count

    def lookup_hash(self, block_hash: bytes) -> int | None:
        """Side-effect-free lookup used by `get_num_new_matched_tokens`."""
        return self.hash_to_block.get(block_hash)

    def _alloc_raw_block(self) -> int | None:
        if self.free_list:
            blk = self.free_list.popleft()
            assert self.pin_counts[blk] == 0
            assert self.block_to_hash[blk] is None
            return blk
        if self.lru_cached:
            old_hash, blk = self.lru_cached.popitem(last=False)
            assert self.pin_counts[blk] == 0
            popped = self.hash_to_block.pop(old_hash, None)
            assert popped == blk
            self.block_to_hash[blk] = None
            return blk
        return None

    def pin_existing(self, blk: int) -> None:
        assert 0 <= blk < self.num_blocks
        if self.pin_counts[blk] == 0:
            blk_hash = self.block_to_hash[blk]
            if blk_hash is not None:
                removed = self.lru_cached.pop(blk_hash, None)
                assert removed == blk
        self.pin_counts[blk] += 1

    def unpin(self, blk: int) -> None:
        assert 0 <= blk < self.num_blocks
        assert self.pin_counts[blk] > 0, f"Block {blk} unpinned when pin_count == 0"
        self.pin_counts[blk] -= 1
        if self.pin_counts[blk] == 0:
            blk_hash = self.block_to_hash[blk]
            if blk_hash is not None:
                self.lru_cached[blk_hash] = blk
            else:
                self.free_list.append(blk)

    def acquire_hashed(self, block_hash: bytes) -> tuple[int | None, bool]:
        """Acquire and pin a DDR block for `block_hash`.

        Returns `(ddr_block_id, already_cached)`:
        - `(blk, True)` if `block_hash` is already valid in DDR (pinned and touched).
        - `(blk, False)` if a fresh/evicted block was bound to `block_hash` and
          pinned; caller must schedule D2H to populate it.
        - `(None, False)` if all DDR blocks are currently pinned.
        """
        existing = self.hash_to_block.get(block_hash)
        if existing is not None:
            self.pin_existing(existing)
            return existing, True

        blk = self._alloc_raw_block()
        if blk is None:
            return None, False
        self.hash_to_block[block_hash] = blk
        self.block_to_hash[blk] = block_hash
        self.pin_counts[blk] = 1
        return blk, False

    def acquire_scratch(self) -> int | None:
        """Acquire and pin an unhashed DDR block for partial/tail state."""
        blk = self._alloc_raw_block()
        if blk is None:
            return None
        self.block_to_hash[blk] = None
        self.pin_counts[blk] = 1
        return blk

    def promote_scratch_to_hashed(self, blk: int, block_hash: bytes) -> int:
        """Promote a pinned unhashed block `blk` to `block_hash` once filled.

        If another block already registered `block_hash` concurrently, leaves
        the existing hashed entry untouched and keeps `blk` as a private
        unhashed pinned block until the caller's normal `unpin(blk)`.
        """
        assert 0 <= blk < self.num_blocks
        assert self.pin_counts[blk] > 0
        assert self.block_to_hash[blk] is None

        existing = self.hash_to_block.get(block_hash)
        if existing is not None and existing != blk:
            # Another request already committed this exact prefix block; switch
            # pin ownership to `existing` (after our merged D2H writes `blk` or
            # caller redirects D2H to `blk` — to avoid racing an in-flight read
            # of `existing`, only switch if caller asks; here we keep `existing`
            # untouched and leave `blk` unhashed if `existing` is already valid).
            return blk

        self.hash_to_block[block_hash] = blk
        self.block_to_hash[blk] = block_hash
        return blk

    def invalidate_and_unpin(self, blk: int) -> None:
        """Drop hash registration (e.g. aborted/failed write) and unpin."""
        assert 0 <= blk < self.num_blocks
        blk_hash = self.block_to_hash[blk]
        if blk_hash is not None:
            self.hash_to_block.pop(blk_hash, None)
            self.lru_cached.pop(blk_hash, None)
            self.block_to_hash[blk] = None
        self.unpin(blk)

    def reset_unpinned_cache(self) -> bool:
        """Clear all unpinned cached blocks back to the free list."""
        if self.num_pinned_blocks > 0:
            return False
        for blk_hash, blk in list(self.lru_cached.items()):
            self.hash_to_block.pop(blk_hash, None)
            self.block_to_hash[blk] = None
            self.free_list.append(blk)
        self.lru_cached.clear()
        return True


class DDRBlockPoolIndex:
    """Multi-group scheduler-side DDR block index."""

    def __init__(
        self,
        groups: Sequence[OffloadGroupSpec],
        num_ddr_blocks: int,
    ) -> None:
        self.groups: dict[int, OffloadGroupSpec] = {g.group_id: g for g in groups}
        self.num_ddr_blocks = num_ddr_blocks
        self.allocators: dict[int, GroupDDRBlockAllocator] = {
            g.group_id: GroupDDRBlockAllocator(g.group_id, num_ddr_blocks)
            for g in groups
        }

    def get_allocator(self, group_id: int) -> GroupDDRBlockAllocator:
        return self.allocators[group_id]

    def reset_cache(self) -> bool:
        if any(alloc.num_pinned_blocks > 0 for alloc in self.allocators.values()):
            return False
        for alloc in self.allocators.values():
            alloc.reset_unpinned_cache()
        return True


@dataclass(slots=True)
class DDRLayerBuffer:
    """Worker-side raw `uint8` DDR backing buffer for a single layer."""

    spec: LayerLayoutSpec
    raw_2d: torch.Tensor  # [num_ddr_blocks, ddr_block_stride_bytes] uint8
    view_4d: torch.Tensor  # [num_ddr_blocks, num_heads, num_states, state_bytes] uint8
    page_view_2d: torch.Tensor  # [num_ddr_blocks, page_size_bytes] uint8
    split_planes_4d: tuple[torch.Tensor, ...] = ()
    shared_across_tp: bool = False
    is_d2h_writer: bool = True


class DDRStoragePool:
    """Worker-side host DDR storage pool for local registered layers.

    Uses `/dev/shm` `SharedOffloadRegion` on Linux for `tp_replicated` groups
    when `share_tp_replicated_ddr=True` and `tp_size > 1`, and falls back
    cleanly to pinned (or plain CPU) `torch.uint8` tensors on macOS, single-rank,
    or restricted-shm environments.
    """

    def __init__(
        self,
        config: PrefillOffloadConfig,
        groups: Sequence[OffloadGroupSpec],
        registered_layer_names: set[str],
        num_ddr_blocks: int,
        *,
        use_pin_memory: bool,
        engine_id: str = "default",
        tp_rank: int = 0,
        tp_size: int = 1,
        pp_rank: int = 0,
        dp_rank: int = 0,
        tp_barrier: Callable[[], None] | None = None,
        tp_all_ok: Callable[[bool], bool] | None = None,
    ) -> None:
        self.config = config
        self.num_ddr_blocks = num_ddr_blocks
        self.layer_buffers: dict[str, DDRLayerBuffer] = {}
        self._shared_regions: list[object] = []
        self._pinned_tensors: list[torch.Tensor] = []

        can_try_shm = (
            sys.platform == "linux"
            and config.share_tp_replicated_ddr
            and tp_size > 1
            and tp_barrier is not None
        )

        for group in groups:
            local_layers = [
                spec
                for name, spec in group.layers.items()
                if name in registered_layer_names
            ]
            if not local_layers:
                continue

            if group.tp_replicated and can_try_shm:
                allocated_shared = self._try_init_shared_group(
                    local_layers=local_layers,
                    group_id=group.group_id,
                    use_pin_memory=use_pin_memory,
                    engine_id=engine_id,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    pp_rank=pp_rank,
                    dp_rank=dp_rank,
                    tp_barrier=tp_barrier,
                    tp_all_ok=tp_all_ok,
                )
                if allocated_shared:
                    continue

            for spec in local_layers:
                raw_2d = self._alloc_private_tensor(
                    num_ddr_blocks,
                    spec.ddr_block_stride_bytes,
                    use_pin_memory=use_pin_memory,
                )
                self.layer_buffers[spec.layer_name] = self._make_layer_buffer(
                    spec,
                    raw_2d,
                    shared_across_tp=False,
                    is_d2h_writer=True,
                )

    def _alloc_private_tensor(
        self,
        num_blocks: int,
        row_stride_bytes: int,
        *,
        use_pin_memory: bool,
    ) -> torch.Tensor:
        pin = False
        if use_pin_memory and torch.cuda.is_available():
            pin = True
        tensor = torch.empty(
            (num_blocks, row_stride_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin,
        )
        return tensor

    def _try_init_shared_group(
        self,
        *,
        local_layers: list[LayerLayoutSpec],
        group_id: int,
        use_pin_memory: bool,
        engine_id: str,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        dp_rank: int,
        tp_barrier: Callable[[], None] | None,
        tp_all_ok: Callable[[bool], bool] | None = None,
    ) -> bool:
        region = None
        local_ok = False
        local_exc: Exception | None = None
        try:
            from vllm.v1.kv_offload.cpu.shared_offload_region import (
                SharedOffloadRegion,
            )

            raw_group_row = sum(
                self.num_ddr_blocks * spec.ddr_block_stride_bytes
                for spec in local_layers
            )
            aligned_total = round_up(raw_group_row, mmap.PAGESIZE)
            region_id = f"{engine_id}_dp{dp_rank}_pp{pp_rank}_g{group_id}"
            region = SharedOffloadRegion(
                engine_id=region_id,
                num_chunks=1,
                rank=None,
                kv_bytes_per_chunk=aligned_total,
                cpu_page_size=aligned_total,
                barrier=tp_barrier,
                populate_shard=(tp_rank, tp_size) if tp_barrier is not None else None,
            )
            assert region.mmap_obj is not None
            local_ok = True
        except Exception as exc:
            local_exc = exc

        agreed_ok = tp_all_ok(local_ok) if tp_all_ok is not None else local_ok
        if not agreed_ok:
            if region is not None:
                cleanup_fn = getattr(region, "cleanup", None)
                if callable(cleanup_fn):
                    with contextlib.suppress(Exception):
                        cleanup_fn()
            logger.warning(
                "SharedOffloadRegion unavailable across all TP ranks for group %d "
                "(%s); "
                "falling back uniformly to per-rank DDR buffer.",
                group_id,
                local_exc if local_exc is not None else "peer rank failed",
            )
            return False

        assert region is not None and region.mmap_obj is not None
        flat = torch.frombuffer(region.mmap_obj, dtype=torch.uint8)
        if use_pin_memory and torch.cuda.is_available():
            try:
                from vllm.utils.host_memory import pin_tensor

                pin_tensor(flat)
                self._pinned_tensors.append(flat)
            except Exception as pin_exc:
                # Keep the shared mapping across all TP ranks even if one rank
                # hits RLIMIT_MEMLOCK; RawByteLayerMover automatically falls
                # back to stream-ordered PyTorch copy when `not is_pinned()`.
                logger.warning(
                    "Failed to CUDA-pin SharedOffloadRegion for group %d (%s); "
                    "continuing with pageable shared host memory.",
                    group_id,
                    pin_exc,
                )
        self._shared_regions.append(region)

        is_writer = (tp_rank == 0) if self.config.tp_replicated_single_writer else True
        cursor = 0
        for spec in local_layers:
            span = self.num_ddr_blocks * spec.ddr_block_stride_bytes
            raw_2d = flat[cursor : cursor + span].view(
                self.num_ddr_blocks, spec.ddr_block_stride_bytes
            )
            cursor += span
            self.layer_buffers[spec.layer_name] = self._make_layer_buffer(
                spec,
                raw_2d,
                shared_across_tp=True,
                is_d2h_writer=is_writer,
            )
        return True

    @staticmethod
    def _make_layer_buffer(
        spec: LayerLayoutSpec,
        raw_2d: torch.Tensor,
        *,
        shared_across_tp: bool,
        is_d2h_writer: bool,
    ) -> DDRLayerBuffer:
        assert raw_2d.dtype == torch.uint8 and raw_2d.ndim == 2
        num_blocks, stride_b = raw_2d.shape
        assert stride_b >= spec.page_size_bytes >= spec.unpadded_page_size_bytes

        view_4d = torch.as_strided(
            raw_2d,
            size=(
                num_blocks,
                spec.num_heads,
                spec.num_states,
                spec.state_content_size_bytes,
            ),
            stride=(
                raw_2d.stride(0),
                spec.num_states * spec.state_content_size_bytes,
                spec.state_content_size_bytes,
                1,
            ),
            storage_offset=raw_2d.storage_offset(),
        )
        split_planes: tuple[torch.Tensor, ...] = ()
        if spec.split_scale_bytes > 0:
            data_bytes = spec.state_content_size_bytes - spec.split_scale_bytes
            scale_bytes = spec.split_scale_bytes
            ddr_data_4d = torch.as_strided(
                raw_2d,
                size=(num_blocks, 1, spec.num_states, data_bytes),
                stride=(raw_2d.stride(0), spec.num_states * data_bytes, data_bytes, 1),
                storage_offset=raw_2d.storage_offset(),
            )
            ddr_scale_4d = torch.as_strided(
                raw_2d,
                size=(num_blocks, 1, spec.num_states, scale_bytes),
                stride=(
                    raw_2d.stride(0),
                    spec.num_states * scale_bytes,
                    scale_bytes,
                    1,
                ),
                storage_offset=raw_2d.storage_offset() + spec.num_states * data_bytes,
            )
            split_planes = (ddr_data_4d, ddr_scale_4d)
        page_view_2d = raw_2d[:, : spec.page_size_bytes]
        return DDRLayerBuffer(
            spec=spec,
            raw_2d=raw_2d,
            view_4d=view_4d,
            page_view_2d=page_view_2d,
            split_planes_4d=split_planes,
            shared_across_tp=shared_across_tp,
            is_d2h_writer=is_d2h_writer,
        )

    def get_layer_buffer(self, layer_name: str) -> DDRLayerBuffer | None:
        return self.layer_buffers.get(layer_name)

    def shutdown(self) -> None:
        # Drop all exported tensor views FIRST (including unpin loop locals) so
        # `mmap_obj.close()` inside `SharedOffloadRegion.cleanup()` never raises
        # `BufferError`.
        self.layer_buffers.clear()
        if self._pinned_tensors:
            try:
                from vllm.utils.host_memory import unpin_tensor
            except Exception:
                unpin_tensor = None  # type: ignore[assignment]
            while self._pinned_tensors:
                t = self._pinned_tensors.pop()
                if unpin_tensor is not None:
                    with contextlib.suppress(Exception):
                        unpin_tensor(t)
                del t
        for region in self._shared_regions:
            cleanup_fn = getattr(region, "cleanup", None) or getattr(
                region, "close", None
            )
            if callable(cleanup_fn):
                with contextlib.suppress(Exception):
                    cleanup_fn()
        self._shared_regions.clear()
