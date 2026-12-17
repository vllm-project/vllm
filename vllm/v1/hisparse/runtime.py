# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse device, host, and hot-cache data plane."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import psutil
import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import host_registration_ranges
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.types import HiSparseResidencyUpdate
from vllm.v1.kv_cache_interface import (
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_LEADER_CLASS,
    HiSparseResidencyClass,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
    from vllm.v1.kv_cache_interface import KVCacheConfig

HiSparseTopKResult: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
# trtllm-gen sparse MLA reads up to ~250 rows from the start of its KV cache
# whatever the cache's size: https://github.com/flashinfer-ai/flashinfer/issues/6484
_MIN_STAGED_PREFILL_KV_ROWS = 256


def is_hisparse_decode_batch(attn_metadata: Any | None) -> bool:
    return (
        attn_metadata is not None
        and attn_metadata.num_decode_tokens == attn_metadata.num_actual_tokens
        and attn_metadata.max_query_len == 1
        and attn_metadata.num_reqs == attn_metadata.num_actual_tokens
    )


def is_hisparse_group_prefetch_batch(attn_metadata: Any | None, max_rows: int) -> bool:
    """Prefetch historical KV for a pure decode batch, including verification."""
    return (
        attn_metadata is not None
        and 0 < attn_metadata.num_actual_tokens <= max_rows
        and attn_metadata.num_decode_tokens == attn_metadata.num_actual_tokens
        and 0 < attn_metadata.num_reqs <= attn_metadata.num_actual_tokens
        and 0 < attn_metadata.max_query_len <= max_rows
    )


def _get_max_swap_rows(vllm_config: VllmConfig) -> int:
    max_query_len = max_decode_query_len(vllm_config)
    scheduler_config = vllm_config.scheduler_config
    return min(
        scheduler_config.max_num_batched_tokens,
        scheduler_config.max_num_seqs * max_query_len,
    )


@dataclass(frozen=True, slots=True)
class PagedCacheView:
    cache: torch.Tensor
    attention_cache: torch.Tensor
    block_size: int
    attention_block_stride: int

    @classmethod
    def bind(
        cls,
        raw_tensor: torch.Tensor,
        *,
        dtype: torch.dtype,
        row_width: int,
        byte_offset: int,
        block_stride: int,
        num_blocks: int,
        block_size: int,
    ) -> PagedCacheView:
        itemsize = dtype.itemsize
        assert byte_offset % itemsize == 0 and block_stride % itemsize == 0
        cache = torch.as_strided(
            raw_tensor.view(dtype),
            size=(num_blocks, block_size, row_width),
            stride=(block_stride // itemsize, row_width, 1),
            storage_offset=byte_offset // itemsize,
        )
        row_bytes = row_width * itemsize
        if block_stride % (block_size * row_bytes):
            # Blocks whole rows apart: kernels read the strided cache as flat rows.
            assert block_stride % row_bytes == 0
            return cls(cache, cache, block_size, block_stride // row_bytes)
        attention_cache = (
            raw_tensor[byte_offset:].view(dtype).view(-1, block_size, row_width)
        )
        return cls(cache, attention_cache, block_size, block_stride // row_bytes)


@dataclass(frozen=True, slots=True)
class ResolvedHiSparseConfig:
    top_k: int
    device_buffer_size: int
    # Most host rows one request's decode rows can select in a step: every
    # verification row's top-k.
    max_union_rows: int
    eager_host_mirror: bool = True
    follower_overlap: bool = True
    leader_staging: bool = True
    follower_staging: bool = False

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        model_top_k: int,
        block_size: int | None = None,
    ) -> ResolvedHiSparseConfig | None:
        config = vllm_config.attention_config.hisparse_config
        if config is None:
            return None

        max_query_len = max_decode_query_len(vllm_config)
        min_device_buffer_size = max_query_len * model_top_k
        # Retain the worst-case union of every speculative step's top-k and
        # leave one additional top-k of LRU slack.
        configured_size = config.device_buffer_size
        if configured_size is None:
            device_buffer_size = (max_query_len + 1) * model_top_k
        else:
            device_buffer_size = configured_size

        if device_buffer_size < min_device_buffer_size:
            raise ValueError(
                "HiSparse device_buffer_size must cover every decode query's "
                "index_topk rows. Got "
                f"device_buffer_size={device_buffer_size}, "
                f"max_decode_query_len={max_query_len}, "
                f"index_topk={model_top_k}; expected at least "
                f"{min_device_buffer_size}."
            )
        max_device_buffer_size = torch.iinfo(torch.int16).max + 1
        if device_buffer_size > max_device_buffer_size:
            raise ValueError(
                "HiSparse device_buffer_size exceeds the int16 slot-index "
                f"limit: got {device_buffer_size}, maximum is "
                f"{max_device_buffer_size}."
            )
        if configured_size is not None and block_size is not None:
            padding = -device_buffer_size % block_size
            if padding:
                logger.warning(
                    "HiSparse device_buffer_size=%d is not aligned to the "
                    "%d-token kernel block size and allocates %d unused "
                    "padding rows per hot group. Use %d to use all allocated "
                    "rows.",
                    device_buffer_size,
                    block_size,
                    padding,
                    device_buffer_size + padding,
                )
        return cls(
            top_k=model_top_k,
            device_buffer_size=device_buffer_size,
            max_union_rows=min_device_buffer_size,
            eager_host_mirror=config.eager_host_mirror,
            follower_overlap=config.follower_overlap,
            leader_staging=config.leader_staging,
            follower_staging=config.follower_staging,
        )


def _check_residency_shared_memory(
    device: torch.device, config: ResolvedHiSparseConfig
) -> None:
    """Reject a config whose residency resolver exceeds per-block shared memory."""
    # Minimum resolver layout: union hash keys and values (plus an empty slot),
    # per-chunk offsets, five counters, done bits, and the int16 compacted LRU.
    # The kernel uses remaining shared memory to lower the hash-table load.
    hot_size = config.device_buffer_size
    num_chunks = cdiv(hot_size, 32)
    required = 4 * (2 * (config.max_union_rows + 1) + 3 * num_chunks + 7) + 2 * hot_size
    device_index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    available = get_max_shared_memory_bytes(device_index)
    if required > available:
        raise ValueError(
            "HiSparse residency resolution needs "
            f"{required} B of shared memory per block for "
            f"device_buffer_size={config.device_buffer_size} and "
            f"{config.max_union_rows} rows per request "
            "(decode query length x index_topk), but the device allows "
            f"{available} B. Lower device_buffer_size or num_speculative_tokens."
        )


def check_hisparse_host_memory(pool_bytes: int) -> None:
    """Reject a physical host-pool allocation that cannot fit in RAM."""
    mem = psutil.virtual_memory()
    if pool_bytes > mem.available * 0.95:
        raise ValueError(
            f"HiSparse pinned host pool needs ~{pool_bytes / 2**30:.0f} GiB "
            f"but only {mem.available / 2**30:.0f} GiB of RAM is available. "
            "Lower the HiSparseConnector host_pool_gib or leave headroom "
            "for co-tenants."
        )


def allocate_pinned_host_pool(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate and deterministically register an exact-size host KV region."""
    page = 4096
    padded_size = round_up(size, page)
    backing = torch.empty(padded_size + page, dtype=torch.int8, device="cpu")
    aligned_offset = (-backing.data_ptr()) % page
    registered = backing[aligned_offset : aligned_offset + padded_size]
    pin_tensor(registered)
    return registered[:size], registered


def pin_tensor(tensor: torch.Tensor) -> None:
    get_hisparse_backend().pin_tensor(tensor)


class HiSparseHostPool:
    """Keep the single host backing and its exact registration range."""

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.backing: torch.Tensor | None = None
        self.registered: torch.Tensor | None = None
        self.shared_region: SharedOffloadRegion | None = None
        self.pinned: list[torch.Tensor] = []

    def allocate(self, size: int) -> torch.Tensor:
        if self.backing is not None:
            assert self.backing.numel() == size, "HiSparse host pool size changed."
            return self.backing
        config = self.kv_cache_config
        if config.hisparse_shared_host_pool:
            tensor_sizes = [
                size
                for _, size in sorted(
                    (tensor.offset + i * tensor.layer_stride, tensor.layer_stride)
                    for tensor in config.kv_cache_tensors
                    if tensor.host_resident
                    for i in range(len(tensor.layers))
                )
            ]
            assert config.hisparse_host_num_blocks is not None
            assert config.hisparse_host_block_stride is not None
            self.pinned, self.shared_region = allocate_hisparse_host_pools(
                self.vllm_config,
                tensor_sizes,
                config.hisparse_host_num_blocks,
                config.hisparse_host_block_stride,
            )
            self.registered = self.shared_region.base_tensor
            self.backing = self.registered[:size]
        else:
            check_hisparse_host_memory(size)
            self.backing, self.registered = allocate_pinned_host_pool(size)
            self.pinned = [self.registered]
        return self.backing


_host_pools: dict[str, HiSparseHostPool] = {}


def get_hisparse_host_pool(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> HiSparseHostPool:
    """Return the engine's host pool, which outlives the profiling KV cache."""
    instance_id = vllm_config.instance_id
    if instance_id not in _host_pools:
        _host_pools[instance_id] = HiSparseHostPool(vllm_config, kv_cache_config)
    return _host_pools[instance_id]


def drop_hisparse_host_pool(vllm_config: VllmConfig) -> None:
    _host_pools.pop(vllm_config.instance_id, None)


def use_shared_hisparse_host_pool(vllm_config: VllmConfig) -> bool:
    """Whether replicated MLA host KV can share one mmap per node."""
    parallel = vllm_config.parallel_config
    return (
        get_hisparse_backend().supports_shared_host_pool
        and parallel.tensor_parallel_size > 1
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.world_size == parallel.tensor_parallel_size
        and parallel.distributed_executor_backend == "mp"
    )


def get_hisparse_host_leader_rank(
    vllm_config: VllmConfig, tp_rank: int | None = None
) -> int:
    """TP rank that creates and writes this node's shared host pool.

    Args:
        vllm_config: Engine config; its `local_world_size` sets the node size.
        tp_rank: TP rank to resolve; defaults to this process's TP rank.

    Returns:
        The first TP rank on `tp_rank`'s node.

    """
    if tp_rank is None:
        tp_rank = get_tensor_model_parallel_rank()
    local_world_size = vllm_config.parallel_config.local_world_size
    return tp_rank // local_world_size * local_world_size


def get_hisparse_host_block_stride(
    page_size_bytes: int, *, use_shared_host_pool: bool
) -> int:
    if use_shared_host_pool:
        return round_up(page_size_bytes, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
    return page_size_bytes


def allocate_hisparse_host_pools(
    vllm_config: VllmConfig,
    tensor_sizes: list[int],
    num_blocks: int,
    host_block_stride: int,
) -> tuple[list[torch.Tensor], SharedOffloadRegion]:
    """Allocate one host mmap shared by each node's TP ranks."""
    tp_group = get_tp_group()
    local_world_size = vllm_config.parallel_config.local_world_size
    region = SharedOffloadRegion(
        engine_id=(
            f"hisparse_{vllm_config.instance_id}_"
            f"dp{vllm_config.parallel_config.data_parallel_index}_"
            f"tp{get_hisparse_host_leader_rank(vllm_config)}"
        ),
        num_chunks=1,
        rank=0,
        kv_bytes_per_chunk=num_blocks * host_block_stride,
        cpu_page_size=sum(tensor_sizes),
        barrier=tp_group.barrier,
        creator_memory_check=check_hisparse_host_memory,
        populate_shard=(tp_group.rank_in_group % local_world_size, local_world_size),
        num_segments=REGION_SEGMENTS,
    )
    pinned: list[torch.Tensor] = []
    try:
        for start, end in host_registration_ranges(
            tensor_sizes, num_blocks, num_blocks * host_block_stride
        ):
            tensor = region.base_tensor[start:end]
            pin_tensor(tensor)
            pinned.append(tensor)
    except Exception:
        release_pinned_state(pinned, region)
        raise
    return pinned, region


def release_pinned_state(
    pinned_host_pools: list[torch.Tensor],
    shared_host_region: SharedOffloadRegion | None = None,
) -> None:
    """Synchronize and release registered host KV pools."""
    if pinned_host_pools or shared_host_region is not None:
        backend = get_hisparse_backend()
        try:
            torch.accelerator.synchronize()
        except RuntimeError as e:
            logger.warning(
                "HiSparse: device context unusable at teardown (%s); leaving "
                "%d host-pool tensors pinned for kernel exit reclaim.",
                e,
                len(pinned_host_pools),
            )
            return

        release_start = time.perf_counter()
        freed_bytes = 0
        while pinned_host_pools:
            tensor = pinned_host_pools[-1]
            try:
                backend.unpin_tensor(tensor)
            except RuntimeError as error:
                logger.warning(
                    "HiSparse: host unregister failed (%s); leaving "
                    "%d host-pool tensors pinned for kernel exit reclaim.",
                    error,
                    len(pinned_host_pools),
                )
                break
            freed_bytes += tensor.nbytes
            pinned_host_pools.pop()
        if freed_bytes:
            logger.info(
                "HiSparse: unpinned %.1f GiB of host pool in %.1fs.",
                freed_bytes / 2**30,
                time.perf_counter() - release_start,
            )

    if shared_host_region is not None:
        shared_host_region.cleanup()


def hisparse_prefill_staging_remap(
    block_table: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Renumber blocks without a data-dependent CUDA output allocation."""
    block_ids = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=block_table.device),
            block_table.flatten().clamp(min=0).to(torch.int32),
        )
    )
    sorted_ids, permutation = torch.sort(block_ids)
    is_new = torch.cat(
        (
            torch.ones(1, dtype=torch.bool, device=block_table.device),
            sorted_ids[1:] != sorted_ids[:-1],
        )
    )
    compact_sorted = torch.cumsum(is_new, dim=0, dtype=torch.int32) - 1
    inverse = torch.empty_like(compact_sorted)
    inverse.scatter_(0, permutation, compact_sorted)

    unique_ids = torch.full_like(sorted_ids, -1)
    unique_ids.scatter_(0, compact_sorted, sorted_ids)
    valid = (
        torch.arange(sorted_ids.numel(), device=block_table.device)
        <= compact_sorted[-1]
    )
    unique_ids = torch.where(valid, unique_ids, -1)
    new_bt = inverse[1:].view_as(block_table)
    offsets = torch.arange(block_size, dtype=torch.int32, device=block_table.device)
    row_ids = (
        torch.where(
            valid[:, None],
            unique_ids[:, None] * block_size + offsets,
            -1,
        )
    ).view(1, -1)
    return new_bt, row_ids


@dataclass(slots=True)
class HiSparsePrefillStagingPlan:
    block_table: torch.Tensor
    row_ids: torch.Tensor
    dst_rows: torch.Tensor
    miss_mask: torch.Tensor
    block_size: int
    first_request: int
    # Host rows with a device copy (revived GPU copies): the flat
    # device-cache row to read instead of DMAing from host, -1 for misses.
    gpu_row_ids: torch.Tensor | None = None
    gpu_source_key: tuple[int, int] | None = None

    def ensure_gpu_sources(
        self,
        device_state_rows: torch.Tensor,
        state_indices: torch.Tensor,
        device_block_size: int,
    ) -> None:
        """Resolve which staged rows can be served from the device cache.

        `device_state_rows` is a device group's persistent table by
        request state row and `state_indices` holds each staged request's
        state row. Computed once per plan and device group (every layer in
        the group shares the table); non-null device pages become
        miss_mask=0 rows gathered device-to-device by `gather_prefill_cache`.
        """
        source_key = (device_state_rows.data_ptr(), device_block_size)
        if self.gpu_source_key == source_key:
            return
        block_size = self.block_size
        if device_block_size <= 0 or block_size % device_block_size != 0:
            return
        device = self.row_ids.device
        num_unique = self.row_ids.shape[1] // block_size
        host_ids = self.row_ids[0].view(num_unique, block_size)[:, 0] // block_size
        new_bt = self.block_table.to(torch.int64)
        num_rows, num_cols = new_bt.shape
        if num_rows == 0 or state_indices.shape[0] < num_rows:
            return
        device_block_table = device_state_rows.index_select(
            0, state_indices[:num_rows].clamp(min=0)
        )
        # One representative (row, col) per unique host block: any request
        # referencing the block holds an equivalent (refcounted) device view.
        flat_pos = torch.arange(num_rows * num_cols, device=device)
        rep = torch.full(
            (num_unique,), num_rows * num_cols, device=device, dtype=torch.int64
        )
        rep.scatter_reduce_(
            0, new_bt.reshape(-1), flat_pos, reduce="amin", include_self=True
        )
        rep_row = (rep // num_cols).clamp(max=device_block_table.shape[0] - 1)
        rep_col = rep % num_cols
        pages_per_block = block_size // device_block_size
        res_pos = rep_col[:, None] * pages_per_block + torch.arange(
            pages_per_block, device=device
        )
        res_cols = device_block_table.shape[1]
        res_blocks = torch.where(
            res_pos < res_cols,
            torch.gather(
                device_block_table.to(torch.int64)[rep_row],
                1,
                res_pos.clamp(max=max(res_cols - 1, 0)),
            ),
            torch.zeros_like(res_pos),
        )
        offsets = torch.arange(block_size, device=device)
        per_off_block = res_blocks[:, offsets // device_block_size]
        gpu_rows = (
            per_off_block * device_block_size + (offsets % device_block_size)[None, :]
        )
        # Block id 0 is the null block in both id spaces.
        valid_rows = self.row_ids.view(num_unique, block_size) >= 0
        hit = (per_off_block > 0) & (host_ids[:, None] > 0) & valid_rows
        self.gpu_row_ids = torch.where(hit, gpu_rows, -1).reshape(1, -1).to(torch.int32)
        self.miss_mask = ((self.gpu_row_ids < 0) & valid_rows.view(1, -1)).int()
        self.gpu_source_key = source_key


def hisparse_staging_block_capacity(seq_lens_cpu: torch.Tensor, block_size: int) -> int:
    return int(((seq_lens_cpu + block_size - 1) // block_size).sum())


def build_hisparse_prefill_staging_plan(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    staging_block_capacity: int,
    first_request: int,
) -> HiSparsePrefillStagingPlan:
    """Build an asynchronous layer-independent host-cache staging remap."""
    device = block_table.device
    used = (seq_lens.to(torch.int64) + block_size - 1) // block_size
    packed_offsets = torch.arange(staging_block_capacity, device=device)
    row_ends = torch.cumsum(used, dim=0)
    rows = torch.searchsorted(row_ends, packed_offsets, right=True)
    valid = rows < block_table.shape[0]
    rows = rows.clamp(max=block_table.shape[0] - 1)
    row_starts = torch.cat((torch.zeros_like(row_ends[:1]), row_ends[:-1]))
    columns = packed_offsets - row_starts[rows]
    valid &= columns < block_table.shape[1]
    flat_positions = rows * block_table.shape[1] + columns.clamp(
        max=block_table.shape[1] - 1
    )
    referenced = torch.where(valid, block_table.flatten()[flat_positions], 0)
    referenced_bt, row_ids = hisparse_prefill_staging_remap(referenced, block_size)
    scratch_index = block_table.numel()
    scatter_positions = torch.where(valid, flat_positions, scratch_index)
    remapped = torch.where(valid, referenced_bt.flatten(), 0)
    new_bt_storage = torch.zeros(scratch_index + 1, dtype=torch.int32, device=device)
    new_bt_storage.scatter_(0, scatter_positions, remapped)
    new_bt = new_bt_storage[:-1].view_as(block_table)
    valid_rows = row_ids >= 0
    dst_rows = torch.arange(row_ids.shape[1], dtype=torch.int32, device=device).view(
        1, -1
    )
    return HiSparsePrefillStagingPlan(
        block_table=new_bt,
        row_ids=row_ids,
        dst_rows=dst_rows,
        miss_mask=valid_rows.to(torch.int32),
        block_size=block_size,
        first_request=first_request,
    )


def _has_hisparse_ops() -> bool:
    try:
        get_hisparse_backend().check_available()
    except RuntimeError:
        return False
    return True


class _SharedTopKState:
    """CUDA-graph-safe residency result shared by index-sharing layers."""

    def __init__(self, device: torch.device, max_rows: int, top_k: int) -> None:
        self.device_topk_rows = torch.full(
            (max_rows, top_k), -1, dtype=torch.int32, device=device
        )
        self.physical_topk_indices = torch.empty_like(self.device_topk_rows)
        self.swap_host_physical_rows = torch.empty(
            (max_rows, top_k), dtype=torch.int32, device=device
        )
        self.swap_device_physical_rows = torch.empty_like(self.swap_host_physical_rows)
        self.swap_counts = torch.empty(max_rows, dtype=torch.int32, device=device)
        self.valid_topk_counts = torch.empty(max_rows, dtype=torch.int32, device=device)


HISPARSE_STAGING_LRU = -2
"""lru_slots value of a staging residency class; the resolver treats every
miss as a fresh copy into the slot equal to its top-k position and never
reads or writes the hot LRU of that class."""


def _create_shared_topk_state(
    device: torch.device, max_rows: int, top_k: int
) -> _SharedTopKState:
    return _SharedTopKState(device, max_rows, top_k)


@dataclass
class ResidencyClass:
    """Replacement state of the layers of one index group that read through
    one device group: they resolve the same top-k against the same tables,
    so one slot map, one LRU and one resolver output serve them all.

    The device group, and with it the hot block table, may be shared with
    other index groups' classes: the role-tiered layout fills leader blocks
    with leaders of several index groups, and the legacy layout puts two
    follower-less leaders in one block. The slot map is not shared: a hot
    slot filled for one layer holds nothing for a layer with another top-k.
    """

    name: HiSparseResidencyClass
    device_global_indices: torch.Tensor
    lru_slots: torch.Tensor
    shared_topk: _SharedTopKState
    swap_stats: torch.Tensor
    swap_stats_host: torch.Tensor
    stats_row_bytes: int = 0
    representative: HiSparseRuntime | None = None
    members: list[HiSparseRuntime] = field(default_factory=list)
    # Set once the caches are bound: misses are re-copied every step instead
    # of entering the hot LRU (see ``_mark_staging_classes``).
    staging: bool = False
    # Rows the resolver last filled; a multi-step forward resolves a new
    # row window per step, so only the same window counts as resolved.
    resolved_rows: slice | None = None

    def is_resolved_for(self, rows: slice) -> bool:
        return self.resolved_rows == rows


@dataclass(frozen=True)
class _ResolveInputs:
    """The forward's decode rows, shared by every class a leader resolves."""

    req_id_per_token: torch.Tensor
    block_table: torch.Tensor
    logical_topk_indices: torch.Tensor
    block_size: int
    num_valid_rows: torch.Tensor
    shared_rows: slice


def _create_copy_stream(device: torch.device) -> torch.Stream:
    return torch.Stream(device=device)


class HiSparseIndexGroup:
    """GPU index-resolution state shared by one leader and its followers.

    Layers keep their replacement state in residency classes, one per
    (device group, index group), assigned when the caches are bound.
    """

    leader: HiSparseRuntime

    def __init__(
        self,
        device: torch.device,
        max_num_reqs: int,
        hot_buffer_stride: int,
        max_swap_rows: int,
        top_k: int,
        copy_stream: torch.Stream | None = None,
        logical_topk_ready: torch.Event | None = None,
    ) -> None:
        self.device = device
        self.max_num_reqs = max_num_reqs
        self.hot_buffer_stride = hot_buffer_stride
        self.max_swap_rows = max_swap_rows
        self.top_k = top_k
        # NPU arange does not support int16 output, so generate int32 then cast.
        self.lru_init = torch.arange(
            hot_buffer_stride, dtype=torch.int32, device=device
        ).to(torch.int16)
        self.stats_dtype = get_hisparse_backend().stats_dtype
        self.copy_stream = (
            copy_stream if copy_stream is not None else _create_copy_stream(device)
        )
        self.logical_topk_ready = logical_topk_ready
        # The forward's top-k, copied into storage this group owns before any
        # resolver reads it. The indexer's output is a compute-stream temporary
        # that later compute kernels may recycle while a copy-stream resolver
        # of another class still reads it; a captured graph owns its pool, where
        # record_stream cannot keep the temporary alive.
        self.topk_rows = torch.empty(
            (max_swap_rows, top_k), dtype=torch.int32, device=device
        )
        # The indexer output the copy stream last staged, kept alive until the
        # next forward begins (see ``HiSparseRuntime._stage_topk``).
        self.live_topk: torch.Tensor | None = None
        self.followers: list[HiSparseRuntime] = []
        self._default_class: ResidencyClass | None = None

    def _create_class(self, name: HiSparseResidencyClass) -> ResidencyClass:
        return ResidencyClass(
            name=name,
            device_global_indices=torch.full(
                (self.max_num_reqs, self.hot_buffer_stride),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            lru_slots=self.lru_init.repeat(self.max_num_reqs, 1).contiguous(),
            shared_topk=_create_shared_topk_state(
                self.device, self.max_swap_rows, self.top_k
            ),
            swap_stats=torch.zeros(2, dtype=self.stats_dtype, device=self.device),
            # Pinned for the device's DMA of the stats back; a CPU device has
            # none and a host without an accelerator has no pinned allocator.
            swap_stats_host=torch.empty(
                2,
                dtype=self.stats_dtype,
                device="cpu",
                pin_memory=self.device.type != "cpu",
            ),
        )

    def default_class(self) -> ResidencyClass:
        """The class of layers not bound to a device group, as when a
        runtime is constructed directly: the index group's own, holding all
        of its layers. Cache binding moves layers into per-group classes."""
        cls = self._default_class
        if cls is None:
            cls = self._default_class = self._create_class(HISPARSE_LEADER_CLASS)
        return cls

    def layers(self) -> list[HiSparseRuntime]:
        return [self.leader, *self.followers]

    def residency_classes(self) -> list[ResidencyClass]:
        """The distinct classes the group's layers read through, in layer
        order. Layers split over several device groups have one each."""
        classes: dict[int, ResidencyClass] = {}
        for runtime in self.layers():
            classes.setdefault(id(runtime.residency_class), runtime.residency_class)
        return list(classes.values())

    def begin_forward(self) -> None:
        for cls in self.residency_classes():
            cls.resolved_rows = None
        self.live_topk = None

    # The legacy layout has a single class per group, and the leader's pass
    # is the one every layer of the group reads; these accessors keep that
    # state reachable as before.
    @property
    def leader_class(self) -> ResidencyClass:
        return self.leader.residency_class

    @property
    def device_global_indices(self) -> torch.Tensor:
        return self.leader_class.device_global_indices

    @property
    def lru_slots(self) -> torch.Tensor:
        return self.leader_class.lru_slots

    @property
    def shared_topk(self) -> _SharedTopKState:
        return self.leader_class.shared_topk

    @property
    def swap_stats(self) -> torch.Tensor:
        return self.leader_class.swap_stats


class HiSparseRuntime:
    """Per-cache host/hot data plane and GPU replacement state."""

    hot: PagedCacheView
    hot_backing: torch.Tensor
    hot_block_table: torch.Tensor
    _host_cache: torch.Tensor
    registered_host_pool: torch.Tensor

    def __init__(
        self,
        config: ResolvedHiSparseConfig,
        max_num_reqs: int,
        row_width: int,
        kv_dtype: torch.dtype,
        device: torch.device | str,
        max_swap_rows: int | None = None,
        index_group: HiSparseIndexGroup | None = None,
        copy_stream: torch.Stream | None = None,
        logical_topk_ready: torch.Event | None = None,
    ) -> None:
        self.backend = get_hisparse_backend()
        self.backend.check_available()
        self.max_num_reqs = max_num_reqs
        self.row_width = row_width
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)
        # Logical slots per request. Physical rows come from its ephemeral HMA
        # block table and need not be contiguous in the shared slab.
        self.hot_buffer_stride = config.device_buffer_size
        self.max_union_rows = config.max_union_rows
        if self.device.type == "cuda":
            _check_residency_shared_memory(self.device, config)

        row_bytes = row_width * kv_dtype.itemsize
        if row_bytes % 16 != 0:
            raise ValueError(
                f"HiSparse requires 16-byte aligned KV rows, got {row_bytes}B."
            )

        self.is_group_leader = index_group is None
        if index_group is None:
            index_group = HiSparseIndexGroup(
                self.device,
                max_num_reqs,
                self.hot_buffer_stride,
                max_swap_rows or max_num_reqs,
                config.top_k,
                copy_stream,
                logical_topk_ready,
            )
            index_group.leader = self
        else:
            index_group.followers.append(self)
        self.index_group = index_group
        self.row_bytes = row_bytes
        self.handle: HiSparseCacheHandle | None = None
        # Set at binding for a cross-layer KV-sharing reader: it resolves its
        # own top-k through its target's class.
        self.kv_sharing_reader = False

        # Until the cache is bound to a device group, the layer reads
        # through its index group's own class; binding moves it into the
        # class of its device group.
        self.residency_class: ResidencyClass = index_group.default_class()
        self.residency_class.members.append(self)
        self.residency_class.stats_row_bytes += row_bytes
        if self.residency_class.representative is None:
            self.residency_class.representative = self

        self.eager_host_mirror = config.eager_host_mirror
        # A backend whose resolver cannot share the device with compute-stream
        # kernels keeps every resolver on the compute stream.
        self.follower_overlap = (
            config.follower_overlap and not self.backend.resolver_on_compute_stream
        )
        self.leader_staging = (
            config.leader_staging and self.backend.leader_classes_stage_misses
        )
        self.follower_staging = self.leader_staging and config.follower_staging
        self._reset_binding_state()

    @property
    def residency_class_name(self) -> HiSparseResidencyClass:
        return self.residency_class.name

    def create_residency_class(self, name: HiSparseResidencyClass) -> ResidencyClass:
        """Class for this bound layer's index group in its device group."""
        return self.index_group._create_class(name)

    def assign_residency_class(self, cls: ResidencyClass) -> None:
        """Make this bound layer read through ``cls``.

        A class holds the layers of one index group in one device group,
        plus any KV-sharing reader of one of those layers: a reader owns no
        cache and resolves its own top-k through its target's tables. Other
        members bound to a different index group or device group mean the
        layout and the attention-side index groups disagree.
        """
        current = self.residency_class
        if current is cls:
            return
        for member in cls.members:
            if member.kv_sharing_reader or member.device_group_index < 0:
                continue
            if member.device_group_index != self.device_group_index or (
                member.index_group is not self.index_group
                and not self.kv_sharing_reader
            ):
                raise RuntimeError(
                    "HiSparse residency class spans two device groups or "
                    "index groups: the layout and the attention index groups "
                    "disagree on which layers share a block table or a top-k."
                )
        current.members.remove(self)
        current.stats_row_bytes -= self.row_bytes
        if current is self.index_group._default_class and not current.members:
            # Every layer moved into a bound class; drop the placeholder
            # state instead of carrying it for the server's lifetime.
            self.index_group._default_class = None
        self.residency_class = cls
        cls.members.append(self)
        cls.stats_row_bytes += self.row_bytes
        cls.representative = cls.members[0]

    @property
    def host_cache(self) -> torch.Tensor:
        return self._host_cache

    def _reset_binding_state(self) -> None:
        self.cache_ops: Any = None
        self.host_pool: HiSparseHostPool | None = None
        self.request_state_indices: torch.Tensor | None = None
        self.device_group_index = -1
        self._layer_ready_event: torch.Event | None = None
        self._swap_staged = False
        self._swap_step = 0
        for name in (
            "hot",
            "hot_backing",
            "hot_block_table",
            "_host_cache",
            "registered_host_pool",
        ):
            if hasattr(self, name):
                delattr(self, name)

    def unbind_cache(self) -> None:
        """Restore the unbound state without unregistering the host pool."""
        self._reset_binding_state()

    def bind_hot_cache(
        self,
        raw_tensor: torch.Tensor,
        *,
        byte_offset: int,
        block_stride: int,
        num_blocks: int,
        block_size: int,
        block_table: torch.Tensor,
        owner: HiSparseRuntime | None = None,
    ) -> None:
        """Bind this runtime's strided view into the shared GPU HMA slab.

        A cross-layer KV-sharing layer binds its target's hot rows and passes
        the target as `owner`. Readers are bound to their target's device
        group, so they already share its residency class (slot map, LRU and
        stats); the owner is only asserted to agree.
        """
        if owner is not None:
            assert self.is_group_leader and not self.index_group.followers
            assert self.residency_class is owner.residency_class
        self.hot = PagedCacheView.bind(
            raw_tensor,
            dtype=self.kv_dtype,
            row_width=self.row_width,
            byte_offset=byte_offset,
            block_stride=block_stride,
            num_blocks=num_blocks,
            block_size=block_size,
        )
        self.hot_backing = raw_tensor
        self.hot_block_table = block_table

    def bind_host_cache(
        self,
        kv_cache: torch.Tensor,
        *,
        registered_host_pool: torch.Tensor | None = None,
    ) -> None:
        if kv_cache.dtype != self.kv_dtype or kv_cache.shape[-1] != self.row_width:
            raise ValueError(
                "HiSparse runtime bound to a KV cache with mismatched "
                f"layout: expected ({self.row_width}, {self.kv_dtype}), got "
                f"({kv_cache.shape[-1]}, {kv_cache.dtype})."
            )
        # Host-resident pool: the cache itself is the only full-size store;
        # every allocated slot is written before the indexer can select it.
        if kv_cache.device.type != "cpu":
            raise ValueError(
                "HiSparse requires a host-resident KV pool; got a KV cache "
                f"on {kv_cache.device}."
            )
        # The pool is pinned via cudaHostRegister (exact-size, deterministic
        # unpin at shutdown); torch's is_pinned() only recognizes its own
        # caching-host-allocator memory, so also accept ranges the model
        # allocator explicitly registered.
        if not (kv_cache.is_pinned() or registered_host_pool is not None):
            raise ValueError("HiSparse host-resident KV pool must be pinned memory.")

        self._host_cache = kv_cache.view(-1, kv_cache.shape[-1])
        self.registered_host_pool = (
            registered_host_pool if registered_host_pool is not None else kv_cache
        )
        self.cache_ops = self.backend.create_cache_ops(self)

    def gather_prefill_cache(
        self,
        kv_cache: torch.Tensor,
        plan: HiSparsePrefillStagingPlan,
        device_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather this runtime's host cache using a shared staging plan."""
        if kv_cache.shape[1] != plan.block_size:
            raise ValueError(
                f"HiSparse staging block size {plan.block_size} does not match "
                f"the KV cache block size {kv_cache.shape[1]}."
            )
        row_width = kv_cache.shape[-1]

        num_blocks = plan.row_ids.shape[1] // plan.block_size
        min_blocks = cdiv(_MIN_STAGED_PREFILL_KV_ROWS, plan.block_size)
        staged = torch.empty(
            (max(num_blocks, min_blocks), plan.block_size, row_width),
            dtype=kv_cache.dtype,
            device=plan.block_table.device,
        )[:num_blocks]
        if plan.gpu_row_ids is not None and device_cache is not None:
            self.backend.gather_device_rows(
                device_cache, staged.view(-1, row_width), plan.gpu_row_ids[0]
            )
        self.cache_ops.hisparse_gather_plan(
            kv_cache.view(-1, row_width),
            staged,
            plan.row_ids,
            plan.dst_rows,
            plan.miss_mask,
        )
        return staged

    def reset_hot_state(self) -> None:
        """Drop all hot-buffer bookkeeping (hits become misses)."""
        group = self.index_group
        compute_stream = torch.accelerator.current_stream()
        compute_stream.wait_stream(group.copy_stream)
        for cls in group.residency_classes():
            cls.device_global_indices.fill_(-1)
            if cls.staging:
                cls.lru_slots.fill_(HISPARSE_STAGING_LRU)
            else:
                cls.lru_slots.copy_(group.lru_init.expand_as(cls.lru_slots))
            cls.swap_stats.zero_()
            cls.resolved_rows = None
        group.copy_stream.wait_stream(compute_stream)

    def invalidate_sorted_slots(
        self,
        sorted_slots: torch.Tensor,
        state_indices: torch.Tensor,
    ) -> None:
        """Drop hot copies using shared, preprocessed invalidation inputs."""
        for cls in self.index_group.residency_classes():
            device_global_indices = cls.device_global_indices
            active_indices = device_global_indices.index_select(0, state_indices)
            positions = torch.searchsorted(sorted_slots, active_indices)
            positions.clamp_(max=sorted_slots.numel() - 1)
            active_indices.masked_fill_(
                sorted_slots[positions] == active_indices,
                -1,
            )
            device_global_indices.index_copy_(0, state_indices, active_indices)

    def begin_forward(self) -> None:
        self._swap_step = 0
        self.index_group.begin_forward()

    @property
    def max_swap_rows(self) -> int:
        return self.index_group.max_swap_rows

    def _step_rows(self, num_tokens: int) -> slice:
        start = self._swap_step * num_tokens
        stop = start + num_tokens
        if stop > self.max_swap_rows:
            raise ValueError(
                "HiSparse swap rows exceed the configured speculative decode "
                f"capacity: stop={stop}, capacity={self.max_swap_rows}."
            )
        self._swap_step += 1
        return slice(start, stop)

    def _launch_residency_kernel(
        self,
        *,
        cls: ResidencyClass,
        device_handle: HiSparseCacheHandle | None = None,
        req_id_per_token: torch.Tensor,
        num_valid_rows: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        block_size: int,
        return_valid_counts: bool = False,
        shared_rows: slice,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> None:
        """Resolve logical top-k positions and compact rows requiring swaps."""
        num_tokens = topk_indices.shape[0]
        hot = self.hot
        host_cache = self.host_cache
        assert hot.block_size == block_size
        request_state_indices = self.request_state_indices
        assert request_state_indices is not None
        shared = cls.shared_topk

        device_topk_rows = shared.device_topk_rows[shared_rows]
        valid_topk_counts = None
        if return_valid_counts:
            valid_topk_counts = (
                shared.valid_topk_counts[shared_rows]
                if valid_counts_out is None
                else valid_counts_out
            )
        physical_topk_indices = (
            shared.physical_topk_indices[shared_rows]
            if attention_indices_out is None
            else attention_indices_out
        )
        swap_host_physical_rows = shared.swap_host_physical_rows[shared_rows]
        swap_device_physical_rows = shared.swap_device_physical_rows[shared_rows]
        swap_counts = shared.swap_counts[shared_rows]

        # Rows past num_valid_rows and rows without request state come out as
        # -1 so the attention kernel masks them.
        self.cache_ops.hisparse_resolve_residency(
            host_cache,
            hot.cache,
            self.hot_block_table,
            topk_indices,
            device_topk_rows,
            cls.device_global_indices,
            cls.lru_slots,
            request_state_indices,
            self.hot_buffer_stride,
            self.max_union_rows,
            cls.swap_stats,
            physical_topk_indices,
            hot.attention_block_stride,
            req_id_per_token[:num_tokens].contiguous(),
            block_table,
            block_size,
            valid_topk_counts,
            swap_host_physical_rows,
            swap_device_physical_rows,
            swap_counts,
            device_handle.block_table if device_handle is not None else None,
            device_handle.view.block_size
            if device_handle is not None and device_handle.view is not None
            else 0,
            num_valid_rows,
        )

    def _swap_rows(self, cls: ResidencyClass, shared_rows: slice) -> None:
        """Gather the host rows ``cls`` resolved into this layer's hot view."""
        hot = self.hot
        shared = cls.shared_topk
        self.cache_ops.hisparse_gather_compact(
            self.host_cache,
            hot.cache,
            shared.swap_host_physical_rows[shared_rows],
            shared.swap_device_physical_rows[shared_rows],
            shared.swap_counts[shared_rows],
        )

    def _record_layer_ready(self, stream: torch.Stream) -> None:
        if self._layer_ready_event is None:
            self._layer_ready_event = torch.Event()
        self._layer_ready_event.record(stream)
        self._swap_staged = True

    def _resolve_class(
        self,
        cls: ResidencyClass,
        inputs: _ResolveInputs,
        *,
        topk_indices: torch.Tensor,
        device_handle: HiSparseCacheHandle,
        stream: torch.Stream,
        return_valid_counts: bool = False,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> None:
        """Resolve ``cls`` once on ``stream`` against this runtime's tables.

        Runs on the class representative: its device_handle and hot block tables
        are the ones every member reads through. A resolver on the compute
        stream reads the indexer's top-k output directly; one on the copy
        stream reads the group's staged copy of it.
        """
        with stream:
            self._launch_residency_kernel(
                cls=cls,
                device_handle=device_handle,
                req_id_per_token=inputs.req_id_per_token,
                num_valid_rows=inputs.num_valid_rows,
                block_table=inputs.block_table,
                topk_indices=topk_indices,
                block_size=inputs.block_size,
                return_valid_counts=return_valid_counts,
                shared_rows=inputs.shared_rows,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
            )
        cls.resolved_rows = inputs.shared_rows

    def _gather_class(
        self,
        cls: ResidencyClass,
        inputs: _ResolveInputs,
        members: Sequence[HiSparseRuntime],
        stream: torch.Stream,
    ) -> None:
        """Gather ``cls``'s miss rows into each member's hot view on ``stream``
        and mark those layers' rows ready."""
        with stream:
            for runtime in members:
                runtime._swap_rows(cls, inputs.shared_rows)
                runtime._record_layer_ready(stream)

    def wait_for_staged_swap(self) -> None:
        if not self._swap_staged or self._layer_ready_event is None:
            raise RuntimeError("HiSparse layer swap was not prefetched.")
        torch.accelerator.current_stream().wait_event(self._layer_ready_event)
        self._swap_staged = False

    def follower_classes(self) -> list[ResidencyClass]:
        """The residency classes other than this layer's that the index
        group's followers read through: one in the role-tiered layout, none
        in the legacy layout where every layer shares the leader's class."""
        classes: dict[int, ResidencyClass] = {}
        for follower in self.index_group.followers:
            if follower.residency_class is not self.residency_class:
                classes.setdefault(
                    id(follower.residency_class), follower.residency_class
                )
        return list(classes.values())

    def _stage_topk(self, inputs: _ResolveInputs) -> torch.Tensor:
        """Copy the forward's top-k into the group's storage on the copy
        stream and return that copy.

        The copy stream then holds the top-k independently of the compute
        stream; `_overlap_followers` adds what it waits for before the
        follower classes' work runs under the leader's attention and MoE.
        """
        group = self.index_group
        compute_stream = torch.accelerator.current_stream()
        if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
            group.copy_stream.wait_event(group.logical_topk_ready)
        else:
            group.copy_stream.wait_stream(compute_stream)
        topk = inputs.logical_topk_indices
        staged = group.topk_rows[inputs.shared_rows]
        with group.copy_stream:
            staged.copy_(topk)
        # Nothing on the compute stream waits for this copy; keep the
        # allocator from handing the indexer's output to a compute-stream
        # allocation before the copy stream has read it. A captured graph owns
        # its pool and ignores record_stream, so the group holds the output
        # until the next forward: nothing captured meanwhile can reuse it.
        if not self.backend.is_current_stream_capturing():
            topk.record_stream(group.copy_stream)
        group.live_topk = topk
        return staged

    def _resolve_follower_classes(
        self,
        follower_classes: Sequence[ResidencyClass],
        inputs: _ResolveInputs,
        *,
        topk_indices: torch.Tensor,
        stream: torch.Stream,
        return_valid_counts: bool,
    ) -> None:
        """Resolve the classes the group's followers read through on
        ``stream``.

        Runs on the class representative: its device and hot block tables
        are the ones every member reads through. A resolver on the compute
        stream reads the indexer's top-k output directly; one on the copy
        stream reads the group's staged copy of it.
        """
        for follower_class in follower_classes:
            if follower_class.is_resolved_for(inputs.shared_rows):
                continue
            representative = follower_class.representative
            assert representative is not None and representative.handle is not None
            representative._resolve_class(
                follower_class,
                inputs,
                topk_indices=topk_indices,
                device_handle=representative.handle,
                stream=stream,
                return_valid_counts=return_valid_counts,
            )

    def _overlap_followers(
        self,
        follower_classes: Sequence[ResidencyClass],
        inputs: _ResolveInputs,
        staged_topk: torch.Tensor,
        return_valid_counts: bool,
    ) -> None:
        """Resolve and gather the follower classes on the copy stream.

        The copy stream has the staged top-k and waits for the leader's own
        resolver and gather, so this work runs under the leader's attention
        and MoE. Each follower layer then waits for its own class before its
        attention.

        Waiting for the leader is not about the top-k: the resolver takes
        every vector core while it runs, so a follower resolver started next
        to the leader's resolver holds back the few small kernels the leader's
        op queues behind it (40 us apiece on A3 instead of 2, more per step
        than the overlap saves). They take a few microseconds; the leader's
        attention and MoE still cover the follower resolves.
        """
        group = self.index_group
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        self._resolve_follower_classes(
            follower_classes,
            inputs,
            topk_indices=staged_topk,
            stream=group.copy_stream,
            return_valid_counts=return_valid_counts,
        )
        for follower_class in follower_classes:
            representative = follower_class.representative
            assert representative is not None
            representative._gather_class(
                follower_class, inputs, follower_class.members, group.copy_stream
            )

    def _resolve_followers_serialized(
        self,
        follower_classes: Sequence[ResidencyClass],
        inputs: _ResolveInputs,
        return_valid_counts: bool,
    ) -> None:
        """Resolve the follower classes after the leader's on the compute
        stream; only their copies overlap the leader's attention."""
        self._resolve_follower_classes(
            follower_classes,
            inputs,
            topk_indices=inputs.logical_topk_indices,
            stream=torch.accelerator.current_stream(),
            return_valid_counts=return_valid_counts,
        )

    def resolve_residency(
        self,
        *,
        device_handle: HiSparseCacheHandle,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
        return_valid_counts: bool = False,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> HiSparseTopKResult:
        """Resolve each residency class once per step and ensure this layer's
        rows are available.

        The leader layer resolves its class and, for a decode batch, also the
        classes of its followers. With the overlap on, it first stages the
        top-k on the copy stream; the follower classes resolve and gather
        there while the leader's resolver, attention and MoE run on the
        compute stream, and each follower waits for its class before its
        attention. Otherwise every resolver runs on the compute stream and
        only the copies overlap. Other batches resolve each class at its
        first layer and gather layer by layer.

        A layer that resolves a class fills every member's hot view: the
        class's slot map serves them all, so a later member hitting a slot
        must find its own layer's rows there.
        """
        num_tokens = logical_topk_indices.shape[0]
        shared_rows = self._step_rows(num_tokens)
        cls = self.residency_class
        group = self.index_group
        hot = self.hot
        assert hot.block_size == block_size
        assert (
            hot.attention_block_stride
            == self.index_group.leader.hot.attention_block_stride
        )

        inputs = _ResolveInputs(
            req_id_per_token=req_id_per_token,
            block_table=block_table,
            logical_topk_indices=logical_topk_indices,
            block_size=block_size,
            num_valid_rows=num_valid_rows,
            shared_rows=shared_rows,
        )
        compute_stream = torch.accelerator.current_stream()
        resolved_here = False
        follower_classes: Sequence[ResidencyClass] = []
        if self.is_group_leader:
            follower_classes = (
                self.follower_classes() if device_handle.prefetch_decode_group else []
            )
            overlap = bool(follower_classes) and self.follower_overlap
            staged_topk = self._stage_topk(inputs) if overlap else None
            if not cls.is_resolved_for(shared_rows):
                resolved_here = True
                self._resolve_class(
                    cls,
                    inputs,
                    topk_indices=inputs.logical_topk_indices,
                    device_handle=device_handle,
                    stream=compute_stream,
                    return_valid_counts=return_valid_counts,
                    attention_indices_out=attention_indices_out,
                    valid_counts_out=valid_counts_out,
                )
            if follower_classes:
                if staged_topk is not None:
                    # The leader's own gather stays on the compute stream: its
                    # attention would otherwise wait for the follower resolves.
                    if resolved_here:
                        self._gather_class(cls, inputs, cls.members, compute_stream)
                    self._overlap_followers(
                        follower_classes, inputs, staged_topk, return_valid_counts
                    )
                else:
                    self._resolve_followers_serialized(
                        follower_classes, inputs, return_valid_counts
                    )
        elif not cls.is_resolved_for(shared_rows):
            resolved_here = True
            representative = cls.representative or self
            representative._resolve_class(
                cls,
                inputs,
                topk_indices=inputs.logical_topk_indices,
                device_handle=representative.handle or device_handle,
                stream=compute_stream,
                return_valid_counts=return_valid_counts,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
            )

        if not (follower_classes and self.follower_overlap):
            if resolved_here or not self._swap_staged:
                # The resolvers ran on the compute stream; the copies overlap
                # the attention that follows.
                group.copy_stream.wait_stream(compute_stream)
                if resolved_here and self.is_group_leader:
                    self._gather_class(cls, inputs, cls.members, group.copy_stream)
                else:
                    self._gather_class(cls, inputs, [self], group.copy_stream)
            for follower_class in follower_classes:
                follower = follower_class.representative
                assert follower is not None
                follower._gather_class(
                    follower_class,
                    inputs,
                    follower_class.members,
                    group.copy_stream,
                )
        self.wait_for_staged_swap()

        physical_topk_indices = cls.shared_topk.physical_topk_indices[shared_rows]
        if return_valid_counts:
            return (
                physical_topk_indices,
                cls.shared_topk.valid_topk_counts[shared_rows],
            )
        return physical_topk_indices


class HiSparseSlotInvalidator:
    """Drop hot copies of rewritten host slots for many index groups at once."""

    def __init__(self, request_state_indices: torch.Tensor) -> None:
        self.request_state_indices = request_state_indices
        self._group_tables: dict[tuple[int, ...], torch.Tensor] = {}

    def __call__(
        self,
        leaders: list[HiSparseRuntime],
        written_slots: torch.Tensor,
        req_id_per_token: torch.Tensor,
    ) -> None:
        num_tokens = min(written_slots.numel(), req_id_per_token.numel())
        if num_tokens == 0 or not leaders:
            return
        # Every class owns a slot map; recycled host slots must be dropped
        # from all of them, once each.
        classes: dict[int, ResidencyClass] = {}
        for leader in leaders:
            for cls in leader.index_group.residency_classes():
                classes.setdefault(id(cls), cls)
        tables = [cls.device_global_indices for cls in classes.values()]
        key = tuple(table.data_ptr() for table in tables)
        group_table = self._group_tables.get(key)
        if group_table is None:
            if any(table.shape != tables[0].shape for table in tables):
                raise ValueError("HiSparse index groups must share one hot layout.")
            group_table = async_tensor_h2d(
                list(key), self.request_state_indices.device, torch.int64
            )
            self._group_tables[key] = group_table
        num_state_rows, hot_buffer_stride = tables[0].shape
        leaders[0].cache_ops.hisparse_invalidate_written_slots(
            group_table,
            self.request_state_indices,
            req_id_per_token[:num_tokens],
            written_slots[:num_tokens],
            num_state_rows,
            hot_buffer_stride,
        )


def update_hisparse_residency(
    residency: torch.Tensor,
    updates: Mapping[str, HiSparseResidencyUpdate],
    request_ids: Sequence[str],
    request_state_indices: torch.Tensor,
) -> None:
    """Apply scheduled requests' residency changes.

    `residency` is `[device groups, state rows, pages]`: the GPU block of
    each page, or block 0 when the page is read from the host.
    """
    if not updates:
        return
    batch_rows = {request_id: row for row, request_id in enumerate(request_ids)}
    num_groups = residency.shape[0]
    rows: list[int] = []
    pages: list[int] = []
    block_ids: list[list[int]] = [[] for _ in range(num_groups)]
    for request_id, update in updates.items():
        rows.append(batch_rows[request_id])
        pages.extend(update.pages)
        for group_block_ids, update_block_ids in zip(
            block_ids, update.block_ids, strict=True
        ):
            group_block_ids.extend(update_block_ids)
    host_values = np.empty((2 + num_groups, len(pages)), dtype=np.int32)
    host_values[0] = np.repeat(rows, [len(update.pages) for update in updates.values()])
    host_values[1] = pages
    host_values[2:] = block_ids
    values = async_tensor_h2d(
        host_values, device=request_state_indices.device, dtype=torch.int32
    )
    state_rows = request_state_indices[values[0]]
    residency[:, state_rows, values[1]] = values[2:]


class HiSparseCacheHandle:
    """Attention-facing handle for device KV and sparse offload state."""

    def __init__(self, runtime: HiSparseRuntime) -> None:
        self.runtime = runtime
        runtime.handle = self
        # Speculator layers write their rows after the target forward.
        self.draft_layer = False
        self.index_group_caches: list[HiSparseCacheHandle] = [self]
        self._reset_binding_state()

    def _reset_binding_state(self) -> None:
        self.view: PagedCacheView | None = None
        self.residency: torch.Tensor | None = None
        self.block_table: torch.Tensor | None = None
        self.host_block_table: torch.Tensor | None = None
        self.slot_mapping: torch.Tensor | None = None
        self.dummy_batch = False
        self.decode_batch = False
        self.prefetch_decode_group = False
        self.all_context_pages_on_device = True
        self.num_actual_tokens = 0
        self.num_decode_tokens = 0
        self.req_id_per_token: torch.Tensor | None = None
        self.host_mirror_required = False
        self.mirror_slot_mapping: torch.Tensor | None = None
        self.submit_layer_mirror: Callable[[], None] | None = None

    def unbind_cache(self) -> None:
        """Detach KV storage and per-binding metadata, retaining the index group."""
        self._reset_binding_state()
        self.runtime.unbind_cache()

    def prepare_group_for_batch(self, attn_metadata: Any | None) -> None:
        assert self.runtime.is_group_leader
        for cache in self.index_group_caches:
            cache._prepare_for_batch(attn_metadata)

    def _prepare_for_batch(self, attn_metadata: Any | None) -> None:
        self.dummy_batch = attn_metadata is None
        self.runtime.begin_forward()
        self.num_actual_tokens = (
            attn_metadata.num_actual_tokens if attn_metadata is not None else 0
        )
        self.num_decode_tokens = (
            attn_metadata.num_decode_tokens if attn_metadata is not None else 0
        )
        self.req_id_per_token = (
            attn_metadata.req_id_per_token if attn_metadata is not None else None
        )
        self.decode_batch = is_hisparse_decode_batch(attn_metadata)
        # Verification can prefetch old host rows without publishing tentative
        # writes. Device-page writes and host mirroring keep their existing policy.
        self.prefetch_decode_group = self.decode_batch or (
            is_hisparse_group_prefetch_batch(attn_metadata, self.runtime.max_swap_rows)
        )
        self.host_mirror_required = attn_metadata is not None and (
            not self.decode_batch or self.runtime.eager_host_mirror
        )

    def write_target(
        self, num_input_rows: int, num_slot_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert self.view is not None and self.slot_mapping is not None
        num_rows = min(num_input_rows, num_slot_rows, self.num_actual_tokens)
        if self.decode_batch:
            num_rows = min(num_rows, self.runtime.max_num_reqs)
        return self.view.cache, self.slot_mapping[:num_rows], num_rows

    def finish_kv_update(self) -> None:
        if self.dummy_batch:
            return
        if (
            self.submit_layer_mirror is not None
            and not self.decode_batch
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            self.submit_layer_mirror()

    def bind_cache(
        self,
        raw_tensor: torch.Tensor,
        *,
        byte_offset: int,
        block_stride: int,
        num_blocks: int,
        block_size: int,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        self.view = PagedCacheView.bind(
            raw_tensor,
            dtype=self.runtime.kv_dtype,
            row_width=self.runtime.row_width,
            byte_offset=byte_offset,
            block_stride=block_stride,
            num_blocks=num_blocks,
            block_size=block_size,
        )
        self.block_table = block_table
        self.slot_mapping = slot_mapping

    def ensure_prefill_gpu_sources(self, plan: HiSparsePrefillStagingPlan) -> None:
        assert self.view is not None and self.block_table is not None
        state_indices = self.runtime.request_state_indices
        assert state_indices is not None
        plan.ensure_gpu_sources(
            self.block_table,
            state_indices[plan.first_request :],
            self.view.block_size,
        )

    def stage_prefill_rows(
        self, host_cache: torch.Tensor, plan: HiSparsePrefillStagingPlan
    ) -> torch.Tensor:
        device_cache = None
        if self.view is not None and self.block_table is not None:
            self.ensure_prefill_gpu_sources(plan)
            device_cache = self.view.cache
        return self.runtime.gather_prefill_cache(
            host_cache, plan, device_cache=device_cache
        )

    def resolve_residency(
        self,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        *,
        block_size: int,
        num_valid_rows: torch.Tensor,
        return_valid_counts: bool = False,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> HiSparseTopKResult:
        return self.runtime.resolve_residency(
            device_handle=self,
            req_id_per_token=req_id_per_token[: logical_topk_indices.shape[0]],
            block_table=block_table,
            logical_topk_indices=logical_topk_indices,
            block_size=block_size,
            return_valid_counts=return_valid_counts,
            attention_indices_out=attention_indices_out,
            valid_counts_out=valid_counts_out,
            num_valid_rows=num_valid_rows,
        )


def initialize_hisparse_runtime_buffers(
    cache_handles: list[HiSparseCacheHandle],
    *,
    max_num_reqs: int,
) -> None:
    """Allocate the request state shared by every HiSparse runtime."""
    assert cache_handles
    device_view = cache_handles[0].view
    assert device_view is not None
    device = device_view.cache.device
    request_state_indices = torch.full(
        (max_num_reqs,), -1, dtype=torch.int32, device=device
    )
    for cache_handle in cache_handles:
        cache_handle.runtime.request_state_indices = request_state_indices
    if cache_handles[0].runtime.leader_staging:
        _mark_staging_classes(cache_handles, cache_handles[0].runtime.follower_staging)


def _mark_staging_classes(
    cache_handles: list[HiSparseCacheHandle], followers: bool = False
) -> int:
    """Stage the misses of the leader-only classes of a role-tiered layout,
    and with ``followers`` those of its follower classes as well.

    Only a layout with a follower class has something to protect; its leader
    classes hold leaders alone, one per index group, so re-copying their
    misses costs a fraction of the resolver's full path. The classes of the
    legacy layout hold whole index groups and keep their LRU.
    """
    classes: dict[int, ResidencyClass] = {}
    for cache_handle in cache_handles:
        for cls in cache_handle.runtime.index_group.residency_classes():
            classes.setdefault(id(cls), cls)
    if not any(cls.name == HISPARSE_FOLLOWER_CLASS for cls in classes.values()):
        return 0
    staged = 0
    for cls in classes.values():
        leader_only = cls.members and all(m.is_group_leader for m in cls.members)
        if leader_only or (followers and cls.name == HISPARSE_FOLLOWER_CLASS):
            cls.staging = True
            cls.lru_slots.fill_(HISPARSE_STAGING_LRU)
            staged += 1
    if staged:
        logger.info(
            "HiSparse stages the misses of %d classes: they are re-copied "
            "every step instead of entering a hot LRU.",
            staged,
        )
    return staged


def create_hisparse_cache_handle(
    vllm_config: VllmConfig,
    model_top_k: int,
    *,
    is_index_group_leader: bool,
    row_width: int,
    kv_dtype: torch.dtype,
    index_group: HiSparseMLAIndexGroup | None = None,
    device: torch.device | str | None = None,
) -> HiSparseCacheHandle | None:
    config = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k)
    if config is None:
        return None

    max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    max_swap_rows = _get_max_swap_rows(vllm_config)
    if device is None:
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )

    hisparse_group = (
        None
        if is_index_group_leader or index_group is None
        else index_group.hisparse_group
    )
    runtime = HiSparseRuntime(
        config=config,
        max_num_reqs=max_num_reqs,
        max_swap_rows=max_swap_rows,
        row_width=row_width,
        kv_dtype=kv_dtype,
        device=device,
        index_group=hisparse_group,
        copy_stream=index_group.side_stream if index_group is not None else None,
        logical_topk_ready=(
            index_group.logical_topk_ready
            if index_group is not None and index_group.has_indexer
            else None
        ),
    )
    if is_index_group_leader and index_group is not None:
        index_group.hisparse_group = runtime.index_group
    logger.info_once(
        "Enabled experimental HiSparse HMA hot cache: top_k=%d, "
        "device_buffer_size=%d, max_num_seqs=%d.",
        config.top_k,
        config.device_buffer_size,
        max_num_reqs,
    )
    return HiSparseCacheHandle(runtime)
