# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse device, host, and hot-cache data plane."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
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
from vllm.utils.torch_utils import async_tensor_h2d, new_unpooled_stream
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.types import HiSparseResidencyUpdate
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_context

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
    from vllm.v1.kv_cache_interface import KVCacheConfig

HiSparseTopKResult: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
# trtllm-gen sparse MLA reads up to ~250 rows from the start of its KV cache
# whatever the cache's size: https://github.com/flashinfer-ai/flashinfer/issues/6484
_MIN_STAGED_PREFILL_KV_ROWS = 256


def _ubatch_key() -> int | None:
    """Keys per-forward state: DBO microbatches interleave layer by layer, and
    the step thread (None) prepares and finishes the whole step around them."""
    ubatch = dbo_current_ubatch_context()
    return None if ubatch is None else ubatch.id


@dataclass(frozen=True)
class HiSparseForwardState:
    dummy_batch: bool = False
    decode_batch: bool = False
    prefetch_decode_group: bool = False
    host_mirror_required: bool = False
    num_actual_tokens: int = 0
    num_decode_tokens: int = 0
    req_id_per_token: torch.Tensor | None = None
    # Where the forward's rows start in buffers indexed by the whole step's
    # tokens or requests: nonzero only for a later DBO microbatch.
    microbatch: bool = False
    token_offset: int = 0
    request_offset: int = 0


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
    shared_hot_pool: bool = False
    shared_hot_pool_gib: float | None = None
    lookahead_layers: int = 0
    lookahead_mode: str = "speculative"
    nvme_offload_dir: str | None = None
    nvme_io_threads: int = 16
    prefetch_copy_engine: bool = True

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
        if not config.shared_hot_pool and device_buffer_size > max_device_buffer_size:
            raise ValueError(
                "HiSparse device_buffer_size exceeds the int16 slot-index "
                f"limit: got {device_buffer_size}, maximum is "
                f"{max_device_buffer_size}."
            )
        if config.lookahead_layers > 0 and not config.shared_hot_pool:
            raise ValueError(
                "HiSparse lookahead_layers > 0 requires shared_hot_pool=True."
            )
        if config.nvme_offload_dir is not None and not config.shared_hot_pool:
            raise ValueError(
                "HiSparse nvme_offload_dir requires shared_hot_pool=True."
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
            shared_hot_pool=config.shared_hot_pool,
            shared_hot_pool_gib=config.shared_hot_pool_gib,
            lookahead_layers=config.lookahead_layers,
            lookahead_mode=config.lookahead_mode,
            nvme_offload_dir=config.nvme_offload_dir,
            nvme_io_threads=config.nvme_io_threads,
            prefetch_copy_engine=config.prefetch_copy_engine,
        )

    def in_units(self, rows_per_unit: int) -> ResolvedHiSparseConfig:
        """This config with residency tracked in units of `rows_per_unit` rows."""
        sizes = (self.top_k, self.device_buffer_size, self.max_union_rows)
        if any(size % rows_per_unit for size in sizes):
            raise ValueError(
                f"HiSparse top_k={self.top_k}, "
                f"device_buffer_size={self.device_buffer_size} and "
                f"max_union_rows={self.max_union_rows} must be multiples of the "
                f"{rows_per_unit}-row residency unit."
            )
        return replace(
            self,
            top_k=self.top_k // rows_per_unit,
            device_buffer_size=self.device_buffer_size // rows_per_unit,
            max_union_rows=self.max_union_rows // rows_per_unit,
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


def int64_address(tensor: torch.Tensor) -> int:
    """The tensor's address as int64 bits, for storing in an int64 tensor."""
    address = tensor.data_ptr()
    return address - (1 << 64) if address >= 1 << 63 else address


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
            pool = get_hisparse_backend().allocate_host_pool(size)
            if pool is not None:
                self.backing = self.registered = pool
            else:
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
        unlink_owner=(
            tp_group.rank_in_group == get_hisparse_host_leader_rank(vllm_config)
        ),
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
        release_pinned_state(pinned, region, abort_startup=True)
        raise
    return pinned, region


def release_pinned_state(
    pinned_host_pools: list[torch.Tensor],
    shared_host_region: SharedOffloadRegion | None = None,
    *,
    abort_startup: bool = False,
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
        if abort_startup:
            shared_host_region.abort_startup_cleanup()
        else:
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


def _create_shared_topk_state(
    device: torch.device, max_rows: int, top_k: int
) -> _SharedTopKState:
    return _SharedTopKState(device, max_rows, top_k)


def _create_copy_stream(device: torch.device) -> torch.Stream:
    return new_unpooled_stream(device)


class HiSparseIndexGroup:
    """GPU index-resolution state shared by one leader and its followers."""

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
        self.device_global_indices = torch.full(
            (max_num_reqs, hot_buffer_stride),
            -1,
            dtype=torch.int32,
            device=device,
        )
        # NPU arange does not support int16 output, so generate int32 then cast.
        self.lru_init = torch.arange(
            hot_buffer_stride, dtype=torch.int32, device=device
        ).to(torch.int16)
        self.lru_slots = self.lru_init.repeat(max_num_reqs, 1).contiguous()
        self.shared_topk = _create_shared_topk_state(device, max_swap_rows, top_k)
        self.copy_stream = (
            copy_stream if copy_stream is not None else _create_copy_stream(device)
        )
        self.logical_topk_ready = logical_topk_ready
        self.followers: list[HiSparseRuntime] = []
        stats_dtype = get_hisparse_backend().stats_dtype
        self.swap_stats = torch.zeros(2, dtype=stats_dtype, device=device)
        self.swap_stats_host = torch.empty(
            2, dtype=stats_dtype, device="cpu", pin_memory=True
        )
        self.stats_row_bytes = 0


class HiSparseRuntime:
    """Per-cache host/hot data plane and GPU replacement state."""

    hot: PagedCacheView
    hot_backing: torch.Tensor
    hot_block_table: torch.Tensor
    _host_cache: torch.Tensor
    registered_host_pool: torch.Tensor
    # Residency is tracked in units of `rows_per_unit` consecutive rows; the
    # views below are `hot` and the host cache in those units.
    residency_hot: PagedCacheView
    residency_host_cache: torch.Tensor
    # The hot slab as flat units: index i is the unit a resolved index i names.
    hot_units: torch.Tensor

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
        rows_per_unit: int = 1,
    ) -> None:
        self.backend = get_hisparse_backend()
        self.backend.check_available()
        self.max_num_reqs = max_num_reqs
        self.row_width = row_width
        self.rows_per_unit = rows_per_unit
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)
        config = config.in_units(rows_per_unit)
        # Logical slots per request. Physical rows come from its ephemeral HMA
        # block table and need not be contiguous in the shared slab.
        self.hot_buffer_stride = config.device_buffer_size
        self.max_union_rows = config.max_union_rows
        self.use_shared_hot_pool = config.shared_hot_pool
        self.shared_hot_pool_gib = config.shared_hot_pool_gib
        self.lookahead_layers = config.lookahead_layers
        self.lookahead_mode = config.lookahead_mode
        if self.device.type == "cuda" and not self.use_shared_hot_pool:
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
        index_group.stats_row_bytes += rows_per_unit * row_bytes

        self.eager_host_mirror = config.eager_host_mirror
        self._swap_step: defaultdict[int | None, int] = defaultdict(int)
        self._swap_staged: defaultdict[int | None, bool] = defaultdict(bool)
        self._layer_ready_events: defaultdict[int | None, torch.Event] = defaultdict(
            torch.Event
        )
        self._prefetch_input_event = torch.Event()
        self._reset_binding_state()

    @property
    def host_cache(self) -> torch.Tensor:
        return self._host_cache

    def _reset_binding_state(self) -> None:
        self.cache_ops: Any = None
        self.host_pool: HiSparseHostPool | None = None
        self.request_state_indices: torch.Tensor | None = None
        self.device_group_index = -1
        self.shared_pool: Any = None
        self.shared_pool_binding: Any = None
        self.hot_byte_offset: int = 0
        self._swap_step.clear()
        self._swap_staged.clear()
        self._layer_ready_events.clear()
        for name in (
            "hot",
            "hot_backing",
            "hot_block_table",
            "_host_cache",
            "registered_host_pool",
            "residency_hot",
            "residency_host_cache",
            "hot_units",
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
        the target as `owner`: both then track the rows in the owner's slot map.
        """
        if owner is not None:
            assert self.is_group_leader and not self.index_group.followers
            group, owner_group = self.index_group, owner.index_group
            group.device_global_indices = owner_group.device_global_indices
            group.lru_slots = owner_group.lru_slots
            group.swap_stats = owner_group.swap_stats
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
        self.hot_byte_offset = byte_offset
        unit = self.rows_per_unit
        if unit == 1:
            self.residency_hot = self.hot
            self.hot_units = self.hot.attention_cache
            return
        unit_bytes = unit * self.row_width * self.kv_dtype.itemsize
        if block_size % unit or block_stride % unit_bytes:
            raise ValueError(
                f"HiSparse {unit}-row residency units need a block size "
                f"({block_size}) and block stride ({block_stride} B) that are "
                "whole units."
            )
        self.residency_hot = PagedCacheView.bind(
            raw_tensor,
            dtype=self.kv_dtype,
            row_width=unit * self.row_width,
            byte_offset=byte_offset,
            block_stride=block_stride,
            num_blocks=num_blocks,
            block_size=block_size // unit,
        )
        num_units = (raw_tensor.numel() * raw_tensor.element_size() - byte_offset) // (
            unit_bytes
        )
        self.hot_units = (
            raw_tensor.view(torch.uint8)[byte_offset:][: num_units * unit_bytes]
            .view(self.kv_dtype)
            .view(num_units, unit * self.row_width)
        )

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
        self.residency_host_cache = self._host_cache.view(
            -1, self.rows_per_unit * self.row_width
        )
        self.registered_host_pool = (
            registered_host_pool if registered_host_pool is not None else kv_cache
        )
        self.cache_ops = self.backend.create_cache_ops(self)

    def bind_shared_hot_pool(
        self,
        pool: Any,
        *,
        layer_id: int,
        layer_shared_base_unit: int,
        full_backing: torch.Tensor,
        byte_offset: int,
    ) -> None:
        """Bind this runtime to a GPU-wide shared PureLRU hot pool."""
        self.shared_pool = pool
        self.shared_pool_binding = pool.register_layer(
            layer_id=layer_id,
            layer_shared_base_unit=layer_shared_base_unit,
        )
        self.index_group.copy_stream = pool.copy_stream
        self.hot_backing = full_backing
        unit = self.rows_per_unit
        unit_bytes = unit * self.row_width * self.kv_dtype.itemsize
        total_bytes = full_backing.numel() * full_backing.element_size()
        num_units = (total_bytes - byte_offset) // unit_bytes
        flat_view = (
            full_backing.view(torch.uint8)[byte_offset:][: num_units * unit_bytes]
            .view(self.kv_dtype)
            .view(num_units, unit * self.row_width)
        )
        self.hot_units = flat_view
        if unit == 1:
            block_size = self.hot.block_size
            usable_blocks = num_units // block_size
            attn_view = flat_view[: usable_blocks * block_size].view(
                usable_blocks, block_size, self.row_width
            )
            self.hot = replace(self.hot, attention_cache=attn_view)
            self.residency_hot = self.hot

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
        if self.shared_pool is not None:
            self.shared_pool.reset()
        else:
            group.device_global_indices.fill_(-1)
            group.lru_slots.copy_(group.lru_init.expand_as(group.lru_slots))
        group.swap_stats.zero_()
        group.copy_stream.wait_stream(compute_stream)

    def invalidate_sorted_slots(
        self,
        sorted_slots: torch.Tensor,
        state_indices: torch.Tensor,
    ) -> None:
        """Drop hot copies using shared, preprocessed invalidation inputs."""
        if self.rows_per_unit > 1:
            # Slots come in whole blocks, so every unit appears rows_per_unit
            # times in a row.
            sorted_slots = sorted_slots[:: self.rows_per_unit] // self.rows_per_unit
        if self.shared_pool is not None:
            self.shared_pool.mark_dirty(sorted_slots.to(torch.int32))
            return
        device_global_indices = self.index_group.device_global_indices
        active_indices = device_global_indices.index_select(0, state_indices)
        positions = torch.searchsorted(sorted_slots, active_indices)
        positions.clamp_(max=sorted_slots.numel() - 1)
        active_indices.masked_fill_(
            sorted_slots[positions] == active_indices,
            -1,
        )
        device_global_indices.index_copy_(0, state_indices, active_indices)

    def begin_forward(self) -> None:
        key = _ubatch_key()
        self._swap_step[key] = 0
        self._swap_staged[key] = False

    @property
    def max_swap_rows(self) -> int:
        return self.index_group.shared_topk.physical_topk_indices.shape[0]

    def _step_rows(self, num_tokens: int, token_offset: int) -> slice:
        key = _ubatch_key()
        start = self._swap_step[key] * num_tokens + token_offset
        stop = start + num_tokens
        if stop > self.max_swap_rows:
            raise ValueError(
                "HiSparse swap rows exceed the configured speculative decode "
                f"capacity: stop={stop}, capacity={self.max_swap_rows}."
            )
        self._swap_step[key] += 1
        return slice(start, stop)

    def _launch_residency_kernel(
        self,
        *,
        device_handle: HiSparseCacheHandle | None = None,
        req_id_per_token: torch.Tensor,
        num_valid_rows: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        block_size: int,
        return_valid_counts: bool = False,
        shared_rows: slice,
        first_request: int = 0,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> None:
        """Resolve logical top-k positions and compact rows requiring swaps.

        `req_id_per_token` counts from `first_request` of the step's requests.
        """
        num_tokens = topk_indices.shape[0]
        hot = self.residency_hot
        host_cache = self.residency_host_cache
        block_size //= self.rows_per_unit
        assert hot.block_size == block_size
        request_state_indices = self.request_state_indices
        assert request_state_indices is not None
        group = self.index_group
        shared = group.shared_topk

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
            self.hot_block_table[first_request:],
            topk_indices,
            device_topk_rows,
            group.device_global_indices,
            group.lru_slots,
            request_state_indices[first_request:],
            self.hot_buffer_stride,
            self.max_union_rows,
            group.swap_stats,
            physical_topk_indices,
            hot.attention_block_stride,
            req_id_per_token[:num_tokens].contiguous(),
            block_table[first_request:],
            block_size,
            valid_topk_counts,
            swap_host_physical_rows,
            swap_device_physical_rows,
            swap_counts,
            device_handle.block_table if device_handle is not None else None,
            device_handle.view.block_size // self.rows_per_unit
            if device_handle is not None and device_handle.view is not None
            else 0,
            num_valid_rows,
        )

    def _swap_rows(self, shared_rows: slice) -> None:
        hot = self.residency_hot
        shared = self.index_group.shared_topk
        self.cache_ops.hisparse_gather_compact(
            self.residency_host_cache,
            hot.cache,
            shared.swap_host_physical_rows[shared_rows],
            shared.swap_device_physical_rows[shared_rows],
            shared.swap_counts[shared_rows],
        )

    def _resolve_and_stage_shared_pool(
        self,
        *,
        device_handle: HiSparseCacheHandle,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        block_size: int,
        return_valid_counts: bool,
        shared_rows: slice,
        attention_indices_out: torch.Tensor | None,
        valid_counts_out: torch.Tensor | None,
        num_valid_rows: torch.Tensor,
    ) -> None:
        assert self.shared_pool is not None and self.shared_pool_binding is not None
        num_tokens = logical_topk_indices.shape[0]
        group = self.index_group
        shared = group.shared_topk
        first_request = device_handle.forward.request_offset
        request_state_indices = self.request_state_indices
        assert request_state_indices is not None
        physical_topk_indices = (
            shared.physical_topk_indices[shared_rows]
            if attention_indices_out is None
            else attention_indices_out
        )
        valid_topk_counts = None
        if return_valid_counts:
            valid_topk_counts = (
                shared.valid_topk_counts[shared_rows]
                if valid_counts_out is None
                else valid_counts_out
            )
        host_block_units = block_size // self.rows_per_unit
        dev_block_units = (
            device_handle.view.block_size // self.rows_per_unit
            if device_handle is not None and device_handle.view is not None
            else 0
        )
        self.shared_pool.resolve_and_gather(
            binding=self.shared_pool_binding,
            host_cache=self.residency_host_cache,
            logical_units=logical_topk_indices,
            req_id_per_token=req_id_per_token[:num_tokens].contiguous(),
            req_state_indices=request_state_indices[first_request:],
            host_block_table=block_table[first_request:],
            device_block_table=(
                device_handle.block_table if device_handle is not None else None
            ),
            num_valid_rows=num_valid_rows,
            out_physical_units=physical_topk_indices,
            valid_counts=valid_topk_counts,
            swap_stats=group.swap_stats,
            host_block_units=host_block_units,
            dev_block_units=dev_block_units,
            dev_attn_block_stride=self.residency_hot.attention_block_stride,
        )

    def prefetch_residency(
        self,
        *,
        device_handle: HiSparseCacheHandle,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
    ) -> None:
        """Asynchronously prefetch predicted logical units into the shared pool."""
        if self.shared_pool is None or self.shared_pool_binding is None:
            return
        if in_piecewise_cudagraph():
            return
        request_state_indices = self.request_state_indices
        if request_state_indices is None:
            return
        num_tokens = logical_topk_indices.shape[0]
        if num_tokens == 0:
            return
        compute_stream = torch.accelerator.current_stream()
        ubatch = dbo_current_ubatch_context()
        first_request = 0 if ubatch is None else ubatch.request_offset
        host_block_units = block_size // self.rows_per_unit
        dev_block_units = (
            device_handle.view.block_size // self.rows_per_unit
            if device_handle is not None and device_handle.view is not None
            else 0
        )
        # In Copy-Engine mode without an external miss filler, run PureLRU +
        # compaction directly on compute_stream (~12 us) so the cooperative
        # kernel never competes with cuBLASLt GEMMs; H2D DMA runs on its own
        # dedicated hardware Copy Engine stream completely asynchronously.
        if (
            self.shared_pool.use_copy_engine_prefetch
            and self.shared_pool.miss_filler is None
        ):
            self.shared_pool.prefetch_and_gather(
                binding=self.shared_pool_binding,
                host_cache=self.residency_host_cache,
                logical_units=logical_topk_indices,
                req_id_per_token=req_id_per_token[:num_tokens].contiguous(),
                req_state_indices=request_state_indices[first_request:],
                host_block_table=block_table[first_request:],
                device_block_table=(
                    device_handle.block_table if device_handle is not None else None
                ),
                num_valid_rows=num_valid_rows,
                host_block_units=host_block_units,
                dev_block_units=dev_block_units,
                dev_attn_block_stride=self.residency_hot.attention_block_stride,
            )
            return
        self._prefetch_input_event.record(compute_stream)
        pool_stream = self.shared_pool.copy_stream
        pool_stream.wait_event(self._prefetch_input_event)
        with pool_stream:
            self.shared_pool.prefetch_and_gather(
                binding=self.shared_pool_binding,
                host_cache=self.residency_host_cache,
                logical_units=logical_topk_indices,
                req_id_per_token=req_id_per_token[:num_tokens].contiguous(),
                req_state_indices=request_state_indices[first_request:],
                host_block_table=block_table[first_request:],
                device_block_table=(
                    device_handle.block_table if device_handle is not None else None
                ),
                num_valid_rows=num_valid_rows,
                host_block_units=host_block_units,
                dev_block_units=dev_block_units,
                dev_attn_block_stride=self.residency_hot.attention_block_stride,
            )

    def _resolve_and_stage_group(
        self,
        *,
        device_handle: HiSparseCacheHandle,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        block_size: int,
        return_valid_counts: bool,
        shared_rows: slice,
        attention_indices_out: torch.Tensor | None,
        valid_counts_out: torch.Tensor | None,
        num_valid_rows: torch.Tensor,
    ) -> None:
        group = self.index_group
        compute_stream = torch.accelerator.current_stream()
        if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
            group.copy_stream.wait_event(group.logical_topk_ready)
        else:
            group.copy_stream.wait_stream(compute_stream)
        with group.copy_stream:
            if self.shared_pool is not None:
                self._resolve_and_stage_shared_pool(
                    device_handle=device_handle,
                    req_id_per_token=req_id_per_token,
                    block_table=block_table,
                    logical_topk_indices=logical_topk_indices,
                    block_size=block_size,
                    return_valid_counts=return_valid_counts,
                    shared_rows=shared_rows,
                    attention_indices_out=attention_indices_out,
                    valid_counts_out=valid_counts_out,
                    num_valid_rows=num_valid_rows,
                )
                self._mark_staged(group.copy_stream)
                return
            self._launch_residency_kernel(
                device_handle=device_handle,
                req_id_per_token=req_id_per_token,
                num_valid_rows=num_valid_rows,
                block_table=block_table,
                topk_indices=logical_topk_indices,
                block_size=block_size,
                return_valid_counts=return_valid_counts,
                shared_rows=shared_rows,
                first_request=device_handle.forward.request_offset,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
            )
            runtimes = [self]
            if device_handle.forward.prefetch_decode_group:
                runtimes.extend(group.followers)
            for runtime in runtimes:
                runtime._swap_rows(shared_rows)
                runtime._mark_staged(group.copy_stream)

    def _stage_this_layer(self, shared_rows: slice) -> None:
        group = self.index_group
        compute_stream = torch.accelerator.current_stream()
        group.copy_stream.wait_stream(compute_stream)
        with group.copy_stream:
            self._swap_rows(shared_rows)
            self._mark_staged(group.copy_stream)

    def _mark_staged(self, stream: torch.Stream) -> None:
        key = _ubatch_key()
        self._layer_ready_events[key].record(stream)
        self._swap_staged[key] = True

    def wait_for_staged_swap(self) -> None:
        key = _ubatch_key()
        if not self._swap_staged[key]:
            raise RuntimeError("HiSparse layer swap was not prefetched.")
        torch.accelerator.current_stream().wait_event(self._layer_ready_events[key])
        self._swap_staged[key] = False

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
        """Resolve once per group and ensure this layer's rows are available."""
        num_tokens = logical_topk_indices.shape[0]
        shared_rows = self._step_rows(num_tokens, device_handle.forward.token_offset)
        group = self.index_group
        hot = self.hot
        assert hot.block_size == block_size
        assert (
            self.residency_hot.attention_block_stride
            == group.leader.residency_hot.attention_block_stride
        )

        if self.is_group_leader:
            self._resolve_and_stage_group(
                device_handle=device_handle,
                req_id_per_token=req_id_per_token,
                block_table=block_table,
                logical_topk_indices=logical_topk_indices,
                block_size=block_size,
                return_valid_counts=return_valid_counts,
                shared_rows=shared_rows,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
                num_valid_rows=num_valid_rows,
            )

        if not self._swap_staged[_ubatch_key()]:
            self._stage_this_layer(shared_rows)
        self.wait_for_staged_swap()

        physical_topk_indices = group.shared_topk.physical_topk_indices[shared_rows]
        if return_valid_counts:
            return (
                physical_topk_indices,
                group.shared_topk.valid_topk_counts[shared_rows],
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
        units = {leader.rows_per_unit for leader in leaders}
        if len(units) > 1:
            raise ValueError("HiSparse index groups must share one residency unit.")
        unit = units.pop()
        if unit > 1:
            written_slots = written_slots[:num_tokens] // unit
        if leaders[0].shared_pool is not None:
            leaders[0].shared_pool.mark_dirty(
                written_slots[:num_tokens].to(torch.int32)
            )
            return
        tables = [leader.index_group.device_global_indices for leader in leaders]
        key = tuple(int64_address(table) for table in tables)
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
        # Speculator layers write their rows after the target forward.
        self.draft_layer = False
        self.index_group_caches: list[HiSparseCacheHandle] = [self]
        self._forwards: defaultdict[int | None, HiSparseForwardState] = defaultdict(
            HiSparseForwardState
        )
        self._reset_binding_state()

    def _reset_binding_state(self) -> None:
        self.view: PagedCacheView | None = None
        self.residency: torch.Tensor | None = None
        self.block_table: torch.Tensor | None = None
        self.host_block_table: torch.Tensor | None = None
        self.slot_mapping: torch.Tensor | None = None
        self.all_context_pages_on_device = True
        self.clear_forward_state()
        self.mirror_slot_mapping: torch.Tensor | None = None
        self.submit_layer_mirror: Callable[[], None] | None = None

    @property
    def forward(self) -> HiSparseForwardState:
        return self._forwards[_ubatch_key()]

    def clear_forward_state(self) -> None:
        self._forwards.clear()

    def unbind_cache(self) -> None:
        """Detach KV storage and per-binding metadata, retaining the index group."""
        self._reset_binding_state()
        self.runtime.unbind_cache()

    def prepare_group_for_batch(self, attn_metadata: Any | None) -> None:
        assert self.runtime.is_group_leader
        for cache in self.index_group_caches:
            cache._prepare_for_batch(attn_metadata)

    def _prepare_for_batch(self, attn_metadata: Any | None) -> None:
        self.runtime.begin_forward()
        ubatch = dbo_current_ubatch_context()
        key = None if ubatch is None else ubatch.id
        if attn_metadata is None:
            self._forwards[key] = HiSparseForwardState(dummy_batch=True)
            return
        decode_batch = is_hisparse_decode_batch(attn_metadata)
        self._forwards[key] = HiSparseForwardState(
            decode_batch=decode_batch,
            # Verification can prefetch old host rows without publishing tentative
            # writes. Device-page writes and host mirroring keep their existing
            # policy.
            prefetch_decode_group=decode_batch
            or is_hisparse_group_prefetch_batch(
                attn_metadata, self.runtime.max_swap_rows
            ),
            host_mirror_required=not decode_batch or self.runtime.eager_host_mirror,
            num_actual_tokens=attn_metadata.num_actual_tokens,
            num_decode_tokens=attn_metadata.num_decode_tokens,
            req_id_per_token=attn_metadata.req_id_per_token,
            microbatch=ubatch is not None,
            token_offset=0 if ubatch is None else ubatch.token_offset,
            request_offset=0 if ubatch is None else ubatch.request_offset,
        )

    def write_target(
        self, num_input_rows: int, num_slot_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert self.view is not None and self.slot_mapping is not None
        forward = self.forward
        num_rows = min(num_input_rows, num_slot_rows, forward.num_actual_tokens)
        if forward.decode_batch:
            num_rows = min(num_rows, self.runtime.max_num_reqs)
        rows = slice(forward.token_offset, forward.token_offset + num_rows)
        return self.view.cache, self.slot_mapping[rows], num_rows

    def finish_kv_update(self) -> None:
        forward = self.forward
        if forward.dummy_batch:
            return
        # A microbatch leaves mirroring to the end of the step, which sees the
        # other microbatch's rows too.
        if (
            self.submit_layer_mirror is not None
            and not forward.decode_batch
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
            and not forward.microbatch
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

    def prefetch_residency(
        self,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        *,
        block_size: int,
        num_valid_rows: torch.Tensor,
    ) -> None:
        """Asynchronously warm predicted logical units on the shared pool stream."""
        self.runtime.prefetch_residency(
            device_handle=self,
            req_id_per_token=req_id_per_token[: logical_topk_indices.shape[0]],
            block_table=block_table,
            logical_topk_indices=logical_topk_indices,
            block_size=block_size,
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


def create_hisparse_cache_handle(
    vllm_config: VllmConfig,
    model_top_k: int,
    *,
    is_index_group_leader: bool,
    row_width: int,
    kv_dtype: torch.dtype,
    index_group: HiSparseMLAIndexGroup | None = None,
    device: torch.device | str | None = None,
    rows_per_unit: int = 1,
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
        rows_per_unit=rows_per_unit,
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
