# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse worker-side host/hot state and data movement."""

from __future__ import annotations

import functools
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.stats import (
    HiSparseKVConnectorStats,
)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.utils.torch_utils import new_unpooled_stream
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.binding import get_kv_sharing_readers
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparseHostPool,
    HiSparseSlotInvalidator,
    drop_hisparse_host_pool,
    get_hisparse_host_leader_rank,
    int64_address,
    release_pinned_state,
    update_hisparse_residency,
)
from vllm.v1.hisparse.types import HiSparsePageTransfer, HiSparseRowMirror
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
        HiSparseConnectorMetadata,
    )
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion


class _DMADescriptors(NamedTuple):
    src: torch.Tensor
    dst: torch.Tensor
    sizes: torch.Tensor
    src_np: np.ndarray
    dst_np: np.ndarray
    sizes_np: np.ndarray


@dataclass(slots=True)
class _SlotMappingStaging:
    stream: torch.Stream
    event: torch.Event
    slots: torch.Tensor
    candidates: tuple[HiSparseRowMirror, ...] = ()
    num_tokens: int = 0
    device_group_index: int = 0


@dataclass(frozen=True, slots=True)
class _PendingMirror:
    staging: _SlotMappingStaging
    layers: tuple[int, ...]
    ready_event: torch.Event | None


def _allocate_dma_descriptors(size: int) -> _DMADescriptors:
    src, dst, sizes = (torch.empty(size, dtype=torch.int64) for _ in range(3))
    return _DMADescriptors(
        src,
        dst,
        sizes,
        src.numpy(),
        dst.numpy(),
        sizes.numpy(),
    )


_METRICS_INTERVAL = 2000


def _get_hisparse_cache(
    forward_context: dict[str, Any], layer_name: str
) -> HiSparseCacheHandle:
    attention_layer = forward_context[layer_name]
    hisparse_cache = attention_layer.hisparse_cache
    assert hisparse_cache is not None
    return hisparse_cache


def _flatten_row_mirrors(
    row_mirrors: Mapping[str, tuple[HiSparseRowMirror, ...]],
    request_ids: Sequence[str] | None,
) -> tuple[HiSparseRowMirror, ...]:
    ordered_ids = row_mirrors if request_ids is None else request_ids
    return tuple(
        mirror
        for request_id in ordered_ids
        for mirror in row_mirrors.get(request_id, ())
    )


def _select_written_row_mirrors(
    candidates: tuple[HiSparseRowMirror, ...],
    source_slots: np.ndarray,
    device_group_index: int,
) -> tuple[HiSparseRowMirror, ...]:
    """Select and coalesce GPU-written rows from a scheduler-owned envelope."""
    source_slots = source_slots[source_slots >= 0]
    if source_slots.size == 0 or not candidates:
        return ()
    starts = np.asarray([mirror.source_starts for mirror in candidates], dtype=np.int64)
    counts = np.fromiter((mirror.num_rows for mirror in candidates), dtype=np.int64)
    destinations = np.fromiter(
        [mirror.destination_start for mirror in candidates], dtype=np.int64
    )
    if device_group_index >= starts.shape[1]:
        raise RuntimeError("HiSparse row-mirror source index is out of range.")
    source_starts = starts[:, device_group_index]
    order = np.argsort(source_starts)
    matches = np.searchsorted(source_starts[order], source_slots, side="right") - 1
    candidate_ids = order[np.maximum(matches, 0)]
    offsets = source_slots - source_starts[candidate_ids]
    valid = (matches >= 0) & (offsets < counts[candidate_ids])
    if not np.all(valid):
        # A page the scheduler could not map has no host destination, so its
        # rows are simply not mirrorable this step.
        source_slots = source_slots[valid]
        candidate_ids = candidate_ids[valid]
        offsets = offsets[valid]
        if source_slots.size == 0:
            return ()
    sources = starts[candidate_ids] + offsets[:, None]
    destinations = destinations[candidate_ids] + offsets
    boundaries = (
        np.flatnonzero(
            (candidate_ids[1:] != candidate_ids[:-1])
            | (np.diff(destinations) != 1)
            | np.any(np.diff(sources, axis=0) != 1, axis=1)
        )
        + 1
    )
    run_starts = np.concatenate(([0], boundaries))
    run_ends = np.concatenate((boundaries, [destinations.size]))
    return tuple(
        HiSparseRowMirror(
            source_starts=tuple(int(value) for value in sources[start]),
            destination_start=int(destinations[start]),
            num_rows=int(end - start),
        )
        for start, end in zip(run_starts, run_ends, strict=True)
    )


@dataclass(frozen=True)
class _StepShape:
    """The attention-metadata fields a HiSparse forward is prepared from."""

    num_actual_tokens: int
    num_decode_tokens: int
    max_query_len: int
    num_reqs: int
    req_id_per_token: torch.Tensor


@functools.cache
def _uniform_decode_step_shape(
    num_tokens: int, num_reqs: int, device: torch.device
) -> _StepShape:
    """The shape of a whole DBO step, which has no step-wide metadata.

    HiSparse microbatches only uniform decode steps, so every request holds the
    same number of rows. Cached: a server sees few distinct decode shapes.
    """
    query_len, remainder = divmod(num_tokens, num_reqs)
    assert remainder == 0, "HiSparse microbatches only uniform decode steps."
    rows = torch.arange(num_tokens, dtype=torch.int32, device=device)
    return _StepShape(
        num_actual_tokens=num_tokens,
        num_decode_tokens=num_tokens,
        max_query_len=query_len,
        num_reqs=num_reqs,
        req_id_per_token=rows // query_len,
    )


def _create_hisparse_host_events(
    shared_host_region: SharedOffloadRegion | None,
    is_host_writer: bool,
    host_leader_rank: int,
    device: torch.device,
) -> tuple[torch.Event, torch.Event]:
    backend = get_hisparse_backend()
    if shared_host_region is None:
        return torch.Event(), torch.Event()

    events: tuple[torch.Event, torch.Event] | None = None
    ipc_handles = None
    if is_host_writer:
        events = (
            backend.create_ipc_event(),
            backend.create_ipc_event(),
        )
        stream = torch.accelerator.current_stream()
        for event in events:
            event.record(stream)
        ipc_handles = tuple(backend.export_event(event) for event in events)
    tp_group = get_tp_group()
    all_ipc_handles: list[Any] = [None] * tp_group.world_size
    torch.distributed.all_gather_object(
        all_ipc_handles, ipc_handles, group=tp_group.cpu_group
    )
    ipc_handles = all_ipc_handles[host_leader_rank]
    if events is None:
        events = (
            backend.import_event(device, ipc_handles[0]),
            backend.import_event(device, ipc_handles[1]),
        )
    return events


class HiSparseConnectorWorker:
    """Own HiSparse host/hot state and execute its worker-side transfers."""

    _in_step = False
    kv_sharing_handles: tuple[HiSparseCacheHandle, ...] = ()
    shared_host_region: SharedOffloadRegion | None = None
    _slot_mapping_stagings: tuple[_SlotMappingStaging, ...] = ()
    _next_slot_mapping_staging: int = 0
    _slot_mapping_staging: _SlotMappingStaging | None = None
    _pending_mirror: _PendingMirror | None = None

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> None:
        self.backend = get_hisparse_backend()
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self._initialized = False

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        forward_context = self.vllm_config.compilation_config.static_forward_context
        cache_handles: list[HiSparseCacheHandle] = []
        cache_layer_names: list[str] = []
        for group in self.kv_cache_config.kv_cache_groups:
            if not issubclass(group.manager_cls, HiSparseHotManager):
                continue
            for cache_name in group.layer_names:
                assert cache_name.endswith(HISPARSE_HOT_SUFFIX)
                layer_name = cache_name[: -len(HISPARSE_HOT_SUFFIX)]
                cache_handles.append(_get_hisparse_cache(forward_context, layer_name))
                cache_layer_names.append(layer_name)

        if not cache_handles:
            raise RuntimeError("HiSparse connector found no hot-cache handles.")
        self.kv_sharing_handles = tuple(
            chain.from_iterable(get_kv_sharing_readers(forward_context).values())
        )
        hot_backings: dict[int, torch.Tensor] = {}
        host_pools: dict[int, HiSparseHostPool] = {}
        for cache in cache_handles:
            hot_backing = cache.runtime.hot_backing
            hot_backings[hot_backing.untyped_storage().data_ptr()] = hot_backing
            assert cache.runtime.host_pool is not None
            host_pools[id(cache.runtime.host_pool)] = cache.runtime.host_pool
        if len(hot_backings) != 1:
            raise RuntimeError("HiSparse hot tensors must share one GPU backing.")
        hot_backing = next(iter(hot_backings.values()))
        if len(host_pools) != 1:
            raise RuntimeError("HiSparse caches must share one host pool.")
        host_pool = next(iter(host_pools.values()))
        shared_host_region = host_pool.shared_region
        pinned_host_pools = host_pool.pinned
        host_leader_rank = get_hisparse_host_leader_rank(self.vllm_config)
        is_host_writer = (
            shared_host_region is None
            or get_tensor_model_parallel_rank() == host_leader_rank
        )
        host_num_blocks = self.kv_cache_config.hisparse_host_num_blocks
        assert host_num_blocks is not None
        try:
            self.initialize(
                cache_handles,
                cache_layer_names,
                self.vllm_config.scheduler_config.max_num_seqs,
                host_num_blocks,
                hot_backing.device,
                pinned_host_pools,
                shared_host_region=shared_host_region,
                is_host_writer=is_host_writer,
                host_leader_rank=host_leader_rank,
            )
        except Exception:
            release_pinned_state(
                pinned_host_pools,
                shared_host_region,
            )
            for cache in cache_handles:
                cache.unbind_cache()
            drop_hisparse_host_pool(self.vllm_config)
            raise

    def initialize(
        self,
        cache_handles: list[HiSparseCacheHandle],
        cache_layer_names: list[str],
        max_num_reqs: int,
        host_num_blocks: int,
        device: torch.device,
        pinned_host_pools: list[torch.Tensor],
        *,
        shared_host_region: SharedOffloadRegion | None = None,
        is_host_writer: bool = True,
        host_leader_rank: int = 0,
    ) -> None:
        if self._initialized:
            raise RuntimeError("HiSparse connector worker is already initialized.")
        device_view = cache_handles[0].view
        assert device_view is not None
        self.kernel_block_size = device_view.block_size
        self._block_row_offsets = torch.arange(
            self.kernel_block_size, dtype=torch.int32, device=device
        )
        self.host_num_blocks = host_num_blocks
        self.pinned_host_pools = pinned_host_pools
        self.shared_host_region = shared_host_region
        self.is_host_writer = is_host_writer
        self.dma_stream = new_unpooled_stream(device) if self.is_host_writer else None
        self._slot_mapping_stagings = ()
        self._next_slot_mapping_staging = 0
        self._slot_mapping_staging = None
        if self.is_host_writer:
            max_mirror_rows = (
                self.vllm_config.scheduler_config.max_num_batched_tokens
                + max_num_reqs * (self.vllm_config.num_lookahead_tokens + 1)
            )
            staging_stream = new_unpooled_stream(device)
            self._slot_mapping_stagings = tuple(
                _SlotMappingStaging(
                    stream=staging_stream,
                    event=torch.Event(),
                    slots=torch.empty(
                        max_mirror_rows,
                        dtype=torch.int64,
                        pin_memory=True,
                    ),
                )
                for _ in range(2)
            )
            self._slot_mapping_staging = self._slot_mapping_stagings[0]
        self._dma_free_descriptors: list[_DMADescriptors] = []
        self._pending_dma_descriptors: deque[tuple[torch.Event, _DMADescriptors]] = (
            deque()
        )
        self._dma_submitted = False
        self._per_layer_mirrored: set[int] = set()
        self._in_step = False
        self._submitted_mirror_layers: set[int] = set()
        self._layer_ready_events = tuple(torch.Event() for _ in cache_handles)
        self._forward_ready_event = torch.Event()
        self._draft_layers = tuple(
            index for index, cache in enumerate(cache_handles) if cache.draft_layer
        )
        self._draft_mirror_pending = False
        self._pending_mirror = None
        self._set_row_mirrors(())
        self._group_leaders = tuple(
            (layer_name, cache)
            for layer_name, cache in zip(cache_layer_names, cache_handles, strict=True)
            if cache.runtime.is_group_leader
        )
        self.host_write_events = _create_hisparse_host_events(
            shared_host_region, is_host_writer, host_leader_rank, device
        )
        self.host_write_event = self.host_write_events[1]
        self._next_host_write_event = 0
        self.cache_handles = cache_handles
        self.leader_runtimes = [cache.runtime for _, cache in self._group_leaders]
        request_state_indices = {
            indices.data_ptr(): indices
            for cache in cache_handles
            if (indices := cache.runtime.request_state_indices) is not None
        }
        if len(request_state_indices) != 1:
            raise RuntimeError(
                "HiSparse runtimes must share one request-state mapping."
            )
        self.request_state_indices = next(iter(request_state_indices.values()))
        if self.request_state_indices.numel() != max_num_reqs:
            raise RuntimeError(
                "HiSparse request-state mapping does not match max_num_seqs."
            )
        self._invalidate_written_slots = HiSparseSlotInvalidator(
            self.request_state_indices
        )
        self.residency: torch.Tensor | None = next(
            (cache.residency for cache in cache_handles if cache.residency is not None),
            None,
        )
        self._pending_invalid_block_ids: list[int] = []
        # Destination block ids of host copies this worker has run.
        self._completed_host_copy_dst_ids: list[int] = []
        self._post_forward_transfers: list[HiSparsePageTransfer] = []
        self._enqueued_transfer_ids: list[int] = []
        self._pending_transfer_events: deque[tuple[torch.Event, tuple[int, ...]]] = (
            deque()
        )
        self._metrics_calls = 0
        self._metrics_event = torch.Event()
        self._metrics_pending = False
        self._init_dma()
        if self.is_host_writer:
            for layer_index, handle in enumerate(cache_handles):
                # Draft layers are mirrored once in the next start_step instead.
                if not handle.draft_layer:
                    handle.submit_layer_mirror = partial(
                        self._enqueue_layer_mirror, layer_index
                    )
        self._initialized = True

    def set_request_state_indices(self, indices: torch.Tensor) -> None:
        if indices.numel() > self.request_state_indices.numel():
            raise ValueError(
                "HiSparse request-state mapping exceeds max_num_seqs: "
                f"{indices.numel()} > {self.request_state_indices.numel()}."
            )
        if self.backend.is_current_stream_capturing():
            return
        # Attention indexes persistent request state by input-batch row. Refresh
        # that indirection after every batch compaction or reorder.
        self.request_state_indices.fill_(-1)
        self.request_state_indices[: indices.numel()].copy_(indices)
        if self._pending_invalid_block_ids:
            self.invalidate_blocks(self._pending_invalid_block_ids, indices)
            self._pending_invalid_block_ids.clear()

    def _init_dma(self) -> None:
        host_caches = tuple(cache.runtime.host_cache for cache in self.cache_handles)
        device_caches = []
        for cache in self.cache_handles:
            assert cache.view is not None and cache.slot_mapping is not None
            device_caches.append(cache.view.cache)
        self.host_caches = host_caches
        self.device_caches = tuple(device_caches)

        for device_cache, host_cache in zip(device_caches, host_caches):
            row_bytes = device_cache.shape[-1] * device_cache.element_size()
            if (
                device_cache.ndim != 3
                or device_cache.shape[1] != self.kernel_block_size
                or device_cache.stride(1) * device_cache.element_size() != row_bytes
            ):
                raise RuntimeError("HiSparse DMA requires contiguous device rows.")
            if (
                host_cache.ndim != 2
                or not host_cache.is_contiguous()
                or host_cache.shape[1] * host_cache.element_size() != row_bytes
            ):
                raise RuntimeError("HiSparse DMA requires contiguous host rows.")

    def start_step(
        self,
        metadata: HiSparseConnectorMetadata,
        request_state_indices: torch.Tensor | None,
        request_ids: list[str] | None = None,
        num_tokens: int = 0,
    ) -> None:
        if self._slot_mapping_stagings:
            staging = self._slot_mapping_stagings[self._next_slot_mapping_staging]
            assert (
                self._pending_mirror is None
                or staging is not self._pending_mirror.staging
            )
            self._next_slot_mapping_staging ^= 1
            staging.num_tokens = 0
            self._slot_mapping_staging = staging
        self._stage_row_mirror_mapping(num_tokens)
        self._finish_previous_step()
        previous_host_write_event = self.host_write_event
        self.host_write_event = self.host_write_events[self._next_host_write_event]
        self._next_host_write_event ^= 1
        torch.accelerator.current_stream().wait_event(previous_host_write_event)
        if self.shared_host_region is not None and not num_tokens:
            # Without a forward, no TP collective keeps rank 0 from recording
            # a shared event again before every rank has issued its wait.
            get_tp_group().barrier()
        self._release_completed_dma_descriptors()
        self._dma_submitted = False
        mirrors = _flatten_row_mirrors(metadata.row_mirrors, request_ids)
        if self._slot_mapping_staging is not None:
            self._slot_mapping_staging.candidates = mirrors
        self._set_row_mirrors(mirrors)
        self._clear_forward_mirror_state()
        self._in_step = True
        for handle in self.cache_handles:
            handle.all_context_pages_on_device = metadata.all_context_pages_on_device
        for handle in self.kv_sharing_handles:
            handle.all_context_pages_on_device = metadata.all_context_pages_on_device
        self._copy_host_blocks(metadata.host_cow_copies, previous_host_write_event)
        transfers = (
            metadata.command.page_transfers if metadata.command is not None else []
        )
        self._restore_pages([transfer for transfer in transfers if transfer.is_restore])
        self._post_forward_transfers = [
            transfer for transfer in transfers if not transfer.is_restore
        ]
        self._pending_invalid_block_ids.extend(metadata.host_block_ids)
        if request_state_indices is not None:
            self.set_request_state_indices(request_state_indices)
        if metadata.residency_updates:
            assert self.residency is not None
            assert request_state_indices is not None and request_ids is not None
            update_hisparse_residency(
                self.residency,
                metadata.residency_updates,
                request_ids,
                request_state_indices,
            )

    def _clear_forward_mirror_state(self) -> None:
        self._per_layer_mirrored.clear()
        self._submitted_mirror_layers.clear()
        for handle in self.cache_handles:
            handle.clear_forward_state()

    def prepare_forward(
        self, attn_metadata: Mapping[str, Any] | None, num_tokens: int, num_reqs: int
    ) -> None:
        if attn_metadata is None:
            # Only a microbatched step runs a forward without step-wide
            # metadata; each microbatch prepares its own during the forward.
            if num_tokens == 0:
                return
            device = self._block_row_offsets.device
            step = _uniform_decode_step_shape(num_tokens, num_reqs, device)
            attn_metadata = {name: step for name, _ in self._group_leaders}
        for layer_name, handle in self._group_leaders:
            metadata = attn_metadata.get(layer_name)
            if metadata is not None:
                handle.prepare_group_for_batch(metadata)

    def _stage_row_mirror_mapping(self, num_tokens: int) -> None:
        """Snapshot the rows this forward will write, off the compute stream.

        The device slot mapping is a persistent view bound at registration
        time, so the rows are already staged by the time the forward launches.
        """
        state = self._slot_mapping_staging
        if state is None or not num_tokens:
            return
        handle = self.cache_handles[0]
        slots = handle.slot_mapping
        assert slots is not None
        device_group_index = handle.runtime.device_group_index
        start = state.num_tokens
        end = start + num_tokens
        if end > state.slots.shape[0]:
            raise ValueError(
                "HiSparse row mapping exceeds staging capacity: "
                f"{end} > {state.slots.shape[0]}."
            )
        main_stream = torch.accelerator.current_stream()
        state.stream.wait_stream(main_stream)
        with state.stream:
            state.slots[start:end].copy_(
                slots[:num_tokens],
                non_blocking=True,
            )
            state.event.record(state.stream)
        state.num_tokens = end
        state.device_group_index = device_group_index

    def _resolve_row_mirrors(self, state: _SlotMappingStaging) -> None:
        """Compute the final row mirrors from the staged GPU slot mapping."""
        self._set_row_mirrors(
            _select_written_row_mirrors(
                state.candidates,
                state.slots[: state.num_tokens].numpy(),
                state.device_group_index,
            )
        )
        state.num_tokens = 0

    def _copy_host_blocks(
        self,
        host_cow_copies: Sequence[KVCacheBlockCopy],
        previous_host_write_event: torch.Event,
    ) -> None:
        if not host_cow_copies:
            return
        self._completed_host_copy_dst_ids.extend(
            copy.dst_block_id for copy in host_cow_copies
        )
        if self.is_host_writer:
            previous_host_write_event.synchronize()
            copy_kv_cache_blocks_inplace(
                self.host_caches,
                self.host_num_blocks,
                host_cow_copies,
            )
        if self.shared_host_region is not None:
            get_tp_group().barrier()

    def invalidate_blocks(
        self, block_ids: list[int], request_state_indices: torch.Tensor
    ) -> None:
        """Invalidate recycled host slots in this worker's leader runtimes."""
        if not block_ids:
            return
        device = self.cache_handles[0].runtime.device
        staging = torch.tensor(block_ids, dtype=torch.int32, pin_memory=True)
        blocks = staging.to(device, dtype=torch.int32, non_blocking=True)
        slots = (
            blocks[:, None] * self.kernel_block_size + self._block_row_offsets
        ).flatten()
        sorted_slots = torch.sort(slots).values
        state_indices = request_state_indices.to(device=device, dtype=torch.long)
        for runtime in self.leader_runtimes:
            runtime.invalidate_sorted_slots(sorted_slots, state_indices)

    def reset_hot_state(self) -> None:
        for runtime in self.leader_runtimes:
            runtime.reset_hot_state()

    def get_kv_connector_stats(self) -> HiSparseKVConnectorStats | None:
        stats = None
        if self._metrics_pending and self._metrics_event.query():
            stats = HiSparseKVConnectorStats()
            for runtime in self.leader_runtimes:
                group = runtime.index_group
                hits, misses = group.swap_stats_host.tolist()
                if hits or misses:
                    unit = runtime.rows_per_unit
                    stats.record_snapshot(
                        hits * unit, misses * unit, misses * group.stats_row_bytes
                    )
            self._metrics_pending = False
            if stats.is_empty():
                stats = None

        self._metrics_calls += 1
        if (
            self._metrics_calls % _METRICS_INTERVAL == 0
            and not self._metrics_pending
            and not self.backend.is_current_stream_capturing()
        ):
            compute_stream = torch.accelerator.current_stream()
            for runtime in self.leader_runtimes:
                group = runtime.index_group
                compute_stream.wait_stream(group.copy_stream)
                group.swap_stats_host.copy_(group.swap_stats, non_blocking=True)
                group.swap_stats.zero_()
                group.copy_stream.wait_stream(compute_stream)
            self._metrics_event.record()
            self._metrics_pending = True
        return stats

    def _release_completed_dma_descriptors(self) -> None:
        pending = self._pending_dma_descriptors
        while pending and pending[0][0].query():
            _, descriptors = pending.popleft()
            self._dma_free_descriptors.append(descriptors)

    def _acquire_dma_descriptors(self, size: int) -> _DMADescriptors:
        for index, descriptors in enumerate(self._dma_free_descriptors):
            if descriptors.src.numel() >= size:
                return self._dma_free_descriptors.pop(index)
        return _allocate_dma_descriptors(size)

    def _submit_dma_descriptors(
        self,
        descriptors: _DMADescriptors,
        descriptor_count: int,
        transfer_ids: tuple[int, ...] = (),
        ready_event: torch.Event | None = None,
    ) -> None:
        stream = self.dma_stream
        assert stream is not None
        if ready_event is None:
            stream.wait_stream(torch.accelerator.current_stream())
        else:
            stream.wait_event(ready_event)
        completion_event = torch.Event()
        with stream:
            self.backend.swap_blocks_batch(
                descriptors.src[:descriptor_count],
                descriptors.dst[:descriptor_count],
                descriptors.sizes[:descriptor_count],
            )
            self.host_write_event.record(stream)
            completion_event.record(stream)
        self._pending_dma_descriptors.append((completion_event, descriptors))
        self._dma_submitted = True
        if transfer_ids:
            self._pending_transfer_events.append((completion_event, transfer_ids))
            self._enqueued_transfer_ids.extend(transfer_ids)

    def _set_row_mirrors(self, mirrors: tuple[HiSparseRowMirror, ...]) -> None:
        self._row_mirrors = mirrors
        self._row_mirror_destination_starts = np.fromiter(
            (mirror.destination_start for mirror in mirrors),
            dtype=np.int64,
            count=len(mirrors),
        )
        self._row_mirror_counts = np.fromiter(
            (mirror.num_rows for mirror in mirrors),
            dtype=np.int64,
            count=len(mirrors),
        )
        if mirrors:
            self._row_mirror_source_starts = np.asarray(
                [mirror.source_starts for mirror in mirrors], dtype=np.int64
            )
            if self._row_mirror_source_starts.ndim != 2:
                raise RuntimeError("HiSparse DMA source mappings must be rectangular.")
        else:
            self._row_mirror_source_starts = np.empty((0, 0), dtype=np.int64)
        self._row_mirror_num_rows = int(self._row_mirror_counts.sum())

    def _enqueue_row_dma(
        self, layer_indices: Sequence[int], ready_event: torch.Event | None = None
    ) -> None:
        if (
            not layer_indices
            or not self._row_mirror_num_rows
            or not self.is_host_writer
        ):
            return
        mirrors = self._row_mirrors
        num_layers = len(layer_indices)
        descriptor_count = len(mirrors) * num_layers
        descriptors = self._acquire_dma_descriptors(descriptor_count)
        destination_starts = self._row_mirror_destination_starts
        row_counts = self._row_mirror_counts
        for descriptor_offset, layer_index in enumerate(layer_indices):
            cache = self.cache_handles[layer_index]
            device_group_index = cache.runtime.device_group_index
            if device_group_index >= self._row_mirror_source_starts.shape[1]:
                raise RuntimeError("HiSparse row DMA source index is out of range.")
            source_rows = self._row_mirror_source_starts[:, device_group_index]
            source = self.device_caches[layer_index]
            destination = self.host_caches[layer_index]
            row_bytes = source.shape[-1] * source.element_size()
            source_blocks, source_row_offsets = np.divmod(
                source_rows, self.kernel_block_size
            )
            source_out_of_range = (
                np.any(source_blocks < 0)
                or np.any(source_blocks >= source.shape[0])
                or np.any(source_row_offsets + row_counts > self.kernel_block_size)
            )
            if source_out_of_range:
                raise RuntimeError("HiSparse row DMA source is out of range.")
            if np.any(destination_starts < 0) or np.any(
                destination_starts + row_counts > destination.shape[0]
            ):
                raise RuntimeError("HiSparse row DMA index is out of range.")
            descriptor_slice = slice(descriptor_offset, descriptor_count, num_layers)
            descriptors.src_np[descriptor_slice] = (
                int64_address(source)
                + source_blocks * source.stride(0) * source.element_size()
                + source_row_offsets * row_bytes
            )
            descriptors.dst_np[descriptor_slice] = (
                int64_address(destination) + destination_starts * row_bytes
            )
            descriptors.sizes_np[descriptor_slice] = row_counts * row_bytes

        self._submit_dma_descriptors(
            descriptors, descriptor_count, ready_event=ready_event
        )

    def _enqueue_layer_mirror(self, layer_index: int) -> None:
        handle = self.cache_handles[layer_index]
        if not self._in_step or not handle.forward.host_mirror_required:
            return
        if layer_index in self._per_layer_mirrored:
            raise RuntimeError(f"HiSparse layer {layer_index} mirrored twice.")
        state = self._slot_mapping_staging
        if state is not None and state.num_tokens:
            # The staging stream waited on the compute stream before the
            # forward launched, so this only drains pre-forward work that is
            # already queued ahead of the layer kernels: no GPU bubble.
            state.event.synchronize()
            self._resolve_row_mirrors(state)
        self._per_layer_mirrored.add(layer_index)
        next_layer = layer_index + 1
        if (
            next_layer < len(self.cache_handles)
            and self.cache_handles[next_layer].runtime.device_group_index
            == handle.runtime.device_group_index
        ):
            return
        ready_event = self._layer_ready_events[layer_index]
        ready_event.record()
        pending_layers = tuple(
            sorted(self._per_layer_mirrored - self._submitted_mirror_layers)
        )
        self._enqueue_row_dma(
            pending_layers,
            ready_event=ready_event,
        )
        self._submitted_mirror_layers.update(pending_layers)

    def _record_transfer_completion(
        self,
        transfers: list[HiSparsePageTransfer],
        *,
        stream: torch.Stream | None = None,
    ) -> None:
        if not transfers:
            return
        if stream is None:
            if not self.is_host_writer:
                return
            stream = self.dma_stream
        assert stream is not None
        completion_event = torch.Event()
        completion_event.record(stream)
        transfer_ids = tuple(transfer.transfer_id for transfer in transfers)
        self._pending_transfer_events.append((completion_event, transfer_ids))
        self._enqueued_transfer_ids.extend(transfer_ids)

    def _restore_pages(self, transfers: list[HiSparsePageTransfer]) -> None:
        """Copy host pages into device pages on every rank before its forward.

        Covers imported tails and promoted imports. One batched H2D call per
        step, instead of one copy per page and layer, keeps a long promoted
        import from flooding the stream with launches.
        """
        if not transfers:
            return
        num_layers = len(self.cache_handles)
        descriptor_count = len(transfers) * num_layers
        descriptors = self._acquire_dma_descriptors(descriptor_count)
        host_rows = np.fromiter(
            (transfer.host_block_id * self.kernel_block_size for transfer in transfers),
            dtype=np.int64,
            count=len(transfers),
        )
        device_blocks_by_transfer = np.asarray(
            [transfer.device_block_ids for transfer in transfers], dtype=np.int64
        )
        for layer_index, cache in enumerate(self.cache_handles):
            device_blocks = device_blocks_by_transfer[
                :, cache.runtime.device_group_index
            ]
            source = self.host_caches[layer_index]
            destination = self.device_caches[layer_index]
            if np.any(device_blocks < 0) or np.any(
                device_blocks >= destination.shape[0]
            ):
                raise RuntimeError("HiSparse restore destination is out of range.")
            if np.any(host_rows < 0) or np.any(
                host_rows + self.kernel_block_size > source.shape[0]
            ):
                raise RuntimeError("HiSparse restore source is out of range.")
            row_bytes = destination.shape[-1] * destination.element_size()
            descriptor_slice = slice(layer_index, descriptor_count, num_layers)
            descriptors.src_np[descriptor_slice] = (
                int64_address(source) + host_rows * row_bytes
            )
            descriptors.dst_np[descriptor_slice] = (
                int64_address(destination)
                + device_blocks * destination.stride(0) * destination.element_size()
            )
            descriptors.sizes_np[descriptor_slice] = self.kernel_block_size * row_bytes
        stream = torch.accelerator.current_stream()
        self.backend.swap_blocks_batch(
            descriptors.src[:descriptor_count],
            descriptors.dst[:descriptor_count],
            descriptors.sizes[:descriptor_count],
        )
        completion_event = torch.Event()
        completion_event.record(stream)
        self._pending_dma_descriptors.append((completion_event, descriptors))
        self._record_transfer_completion(transfers, stream=stream)

    def _submit_transfers(self, transfers: list[HiSparsePageTransfer]) -> None:
        if self.cache_handles[0].runtime.eager_host_mirror:
            self._record_transfer_completion(transfers)
        else:
            self._enqueue_transfers(transfers)

    def _enqueue_transfers(self, transfers: list[HiSparsePageTransfer]) -> None:
        if not transfers or not self.is_host_writer:
            return
        num_layers = len(self.cache_handles)
        descriptor_count = len(transfers) * num_layers
        descriptors = self._acquire_dma_descriptors(descriptor_count)
        destination_rows = np.fromiter(
            (transfer.host_block_id * self.kernel_block_size for transfer in transfers),
            dtype=np.int64,
            count=len(transfers),
        )
        source_blocks_by_transfer = np.asarray(
            [transfer.device_block_ids for transfer in transfers], dtype=np.int64
        )
        if source_blocks_by_transfer.ndim != 2:
            raise RuntimeError(
                "HiSparse write-back DMA source mappings must be rectangular."
            )
        for layer_index, cache in enumerate(self.cache_handles):
            device_group_index = cache.runtime.device_group_index
            if device_group_index >= source_blocks_by_transfer.shape[1]:
                raise RuntimeError(
                    "HiSparse write-back DMA source index is out of range."
                )
            source_blocks = source_blocks_by_transfer[:, device_group_index]
            source = self.device_caches[layer_index]
            destination = self.host_caches[layer_index]
            if np.any(source_blocks < 0) or np.any(source_blocks >= source.shape[0]):
                raise RuntimeError("HiSparse write-back DMA source is out of range.")
            if np.any(destination_rows < 0) or np.any(
                destination_rows + self.kernel_block_size > destination.shape[0]
            ):
                raise RuntimeError(
                    "HiSparse write-back DMA destination is out of range."
                )
            row_bytes = source.shape[-1] * source.element_size()
            descriptor_slice = slice(layer_index, descriptor_count, num_layers)
            descriptors.src_np[descriptor_slice] = (
                int64_address(source)
                + source_blocks * source.stride(0) * source.element_size()
            )
            descriptors.dst_np[descriptor_slice] = (
                int64_address(destination) + destination_rows * row_bytes
            )
            descriptors.sizes_np[descriptor_slice] = self.kernel_block_size * row_bytes
        self._submit_dma_descriptors(
            descriptors,
            descriptor_count,
            transfer_ids=tuple(transfer.transfer_id for transfer in transfers),
        )

    def _enqueue_host_mirror(
        self,
        ready_event: torch.Event | None = None,
    ) -> None:
        active = [
            (index, handle)
            for index, handle in enumerate(self.cache_handles)
            if handle.forward.num_actual_tokens != 0
        ]
        if not active:
            return

        def mirror_key(handle: HiSparseCacheHandle) -> tuple:
            slots = handle.mirror_slot_mapping
            forward = handle.forward
            return (
                forward.num_actual_tokens,
                forward.num_decode_tokens,
                forward.decode_batch,
                forward.host_mirror_required,
                handle.runtime.eager_host_mirror,
                None if slots is None else slots.data_ptr(),
            )

        keys = {mirror_key(handle) for _, handle in active}
        if len(keys) > 1:
            raise RuntimeError(
                f"HiSparse cache layers disagree on mirror metadata: {list(keys)}."
            )
        cache = active[0][1]
        forward = cache.forward
        if not forward.host_mirror_required:
            return
        dst_slots = cache.mirror_slot_mapping
        if dst_slots is None:
            raise RuntimeError("HiSparse host mirror has no source slot mapping.")
        num_rows = min(forward.num_actual_tokens, dst_slots.numel())
        if num_rows == 0:
            return
        if self.is_host_writer:
            # The drafter has not written its layers' rows yet; the next
            # start_step mirrors them after it runs.
            self._draft_mirror_pending = bool(self._draft_layers)
            expected_layers = {index for index, _ in active}.difference(
                self._draft_layers
            )
            if self._per_layer_mirrored and self._per_layer_mirrored != expected_layers:
                raise RuntimeError(
                    "HiSparse per-layer DMA did not mirror every active layer: "
                    f"expected {sorted(expected_layers)}, got "
                    f"{sorted(self._per_layer_mirrored)}."
                )
            pending_layers = tuple(
                sorted(expected_layers - self._submitted_mirror_layers)
            )
            state = self._slot_mapping_staging
            if state is not None and state.num_tokens:
                if pending_layers or self._draft_mirror_pending:
                    if self.shared_host_region is None:
                        # Defer resolving the staged slot mapping and enqueuing
                        # post-forward mirror DMA to the next step's
                        # _finish_previous_step, so we do not block the host at
                        # the end of every decode forward while the GPU is still
                        # running the previous step.
                        self._pending_mirror = _PendingMirror(
                            staging=state,
                            layers=pending_layers,
                            ready_event=ready_event,
                        )
                    else:
                        # With a shared TP host pool, reader ranks wait on the
                        # IPC host_write_event at the start of the next step
                        # before the writer's _finish_previous_step may run, so
                        # submit and record the mirror DMA before this step ends.
                        state.event.synchronize()
                        self._resolve_row_mirrors(state)
                        if pending_layers:
                            self._enqueue_row_dma(
                                pending_layers, ready_event=ready_event
                            )
                            self._submitted_mirror_layers.update(pending_layers)
            elif pending_layers:
                self._enqueue_row_dma(pending_layers, ready_event=ready_event)
                self._submitted_mirror_layers.update(pending_layers)
        assert forward.req_id_per_token is not None
        self._invalidate_written_slots(
            [handle.runtime for _, handle in active if handle.runtime.is_group_leader],
            dst_slots[:num_rows],
            forward.req_id_per_token[:num_rows],
        )

    def _finish_mirror_phase(self, ready_event: torch.Event | None = None) -> None:
        self._enqueue_host_mirror(ready_event)
        state = self._slot_mapping_staging
        if state is not None and state.num_tokens:
            # Order subsequent compute-stream writes to the persistent GPU
            # slot_mapping buffer (e.g. next step's compute_slot_mappings) after
            # the async D2H staging copy finishes reading it.
            torch.accelerator.current_stream().wait_event(state.event)
            if (
                self._pending_mirror is None
                or state is not self._pending_mirror.staging
            ):
                state.num_tokens = 0
        self._clear_forward_mirror_state()
        self._in_step = False

    def finish_forward(self) -> None:
        compute_stream = torch.accelerator.current_stream()
        self._forward_ready_event.record()
        self._finish_mirror_phase(self._forward_ready_event)
        self._in_step = False
        if self.is_host_writer:
            if self._dma_submitted:
                compute_stream.wait_event(self.host_write_event)
                self._dma_submitted = False
            else:
                self.host_write_event.record(compute_stream)
        self._release_completed_dma_descriptors()

    def _finish_previous_step(self) -> None:
        """Resolve deferred mirrors, mirror draft layers, then hand pages over.

        Runs before this step's work, so after the previous step's drafter and
        after the previous step's pre-forward slot-mapping staging has already
        completed. Deferred target-layer mirrors wait on the previous step's
        forward-ready event; draft-layer mirrors wait on the compute stream
        after the drafter. Post-forward transfers are ordered behind both, so a
        page is never reported host-synced, and its device block never released,
        before all of its rows reach the host. All of them land in the previous
        step's host write event, which this step waits on before its forward
        and its host copies, since the pool may already have evicted the
        finished requests' blocks they read and write.
        """
        pending = self._pending_mirror
        self._pending_mirror = None
        if pending is not None:
            if pending.staging.num_tokens:
                pending.staging.event.synchronize()
                self._resolve_row_mirrors(pending.staging)
            if pending.layers:
                self._enqueue_row_dma(
                    pending.layers, ready_event=pending.ready_event
                )
        if self._draft_mirror_pending:
            self._draft_mirror_pending = False
            self._enqueue_row_dma(self._draft_layers)
        transfers = self._post_forward_transfers
        self._post_forward_transfers = []
        self._submit_transfers(transfers)

    def take_completed_host_cow_copies(self) -> list[int]:
        """Drain host copies this worker has enqueued for this step."""
        completed = self._completed_host_copy_dst_ids
        self._completed_host_copy_dst_ids = []
        return completed

    def take_transfer_updates(self) -> tuple[list[int], list[int]]:
        enqueued = self._enqueued_transfer_ids
        self._enqueued_transfer_ids = []
        completed: list[int] = []
        while self._pending_transfer_events:
            event, transfer_ids = self._pending_transfer_events[0]
            if not event.query():
                break
            self._pending_transfer_events.popleft()
            completed.extend(transfer_ids)
        return enqueued, completed

    def shutdown(self) -> None:
        if not self._initialized:
            return
        self._pending_mirror = None
        if self._slot_mapping_staging is not None:
            self._slot_mapping_staging.stream.synchronize()
        if self.dma_stream is not None:
            self.dma_stream.synchronize()
        release_pinned_state(
            self.pinned_host_pools,
            self.shared_host_region,
        )
        for cache in self.cache_handles:
            cache.unbind_cache()
        drop_hisparse_host_pool(self.vllm_config)
        self._initialized = False
