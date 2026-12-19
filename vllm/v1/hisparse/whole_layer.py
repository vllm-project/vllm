# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-wide LRU planning for host-backed QSA decode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
        HiSparseConnectorMetadata,
    )
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime

MAX_BATCH_SIZE = 256

# QSA layout supported by csrc/hisparse_layer_lru.cu.
QSA_BLOCK_TOPK = 512
QSA_COMPRESS_RATIO = 4
PACKED_TOPK = QSA_BLOCK_TOPK * QSA_COMPRESS_RATIO
TOPK = PACKED_TOPK + QSA_COMPRESS_RATIO - 1  # Include the partial tail.
PAGE_SIZE = 2112
HOT_BUFFER_SIZE = 2 * TOPK  # One decode query plus one top-k of LRU slack.
GROUPS_PER_BANK = HOT_BUFFER_SIZE // QSA_COMPRESS_RATIO


def layer_lru_enabled(config: VllmConfig) -> bool:
    transfer = config.kv_transfer_config
    hisparse = config.attention_config.hisparse_config
    return (
        transfer is not None
        and transfer.kv_connector_extra_config.get("layer_hot_cache") is True
        and hisparse is not None
        and hisparse.device_buffer_size in (None, HOT_BUFFER_SIZE)
        and config.model_config.enforce_eager
        and config.speculative_config is None
        and config.parallel_config.pipeline_parallel_size == 1
        and 0 < config.scheduler_config.max_num_seqs <= MAX_BATCH_SIZE
    )


class LayerHotCache:
    """Worker-local host page epochs and hot-slot ownership for a decode step."""

    def __init__(
        self, num_host_blocks: int, max_num_seqs: int, device: torch.device
    ) -> None:
        self.max_num_seqs = max_num_seqs
        self.frame = 0
        self.host_epoch_cpu = np.zeros(num_host_blocks, dtype=np.int32)
        self.host_epoch = torch.zeros(num_host_blocks, dtype=torch.int32, device=device)
        self.leases = torch.zeros(max_num_seqs, dtype=torch.int32, device=device)
        self.step_error = torch.zeros(1, dtype=torch.int32, device=device)

    def start_step(
        self, metadata: HiSparseConnectorMetadata, request_ids: list[str] | None
    ) -> None:
        self.frame += 1
        self.step_error.zero_()
        epochs = self.host_epoch_cpu
        epochs[list(metadata.allocated_host_block_ids)] = self.frame
        for copy in metadata.host_cow_copies:
            epochs[copy.dst_block_id] = self.frame
        for spans in metadata.row_mirrors.values():
            for span in spans:
                first = span.destination_start // PAGE_SIZE
                last = (span.destination_start + span.num_rows - 1) // PAGE_SIZE
                epochs[first : last + 1] = self.frame
        if metadata.command is not None:
            for transfer in metadata.command.page_transfers:
                if not transfer.is_restore:
                    epochs[transfer.host_block_id] = self.frame
        async_tensor_h2d(epochs, out=self.host_epoch)
        leased = set(metadata.layer_hot_leases)
        flags = np.zeros(self.max_num_seqs, dtype=np.int32)
        for row, req in enumerate(request_ids or ()):
            flags[row] = req in leased
        async_tensor_h2d(flags, out=self.leases)


class LayerLruWorkspace:
    def __init__(self, anchor: torch.Tensor, max_num_seqs: int) -> None:
        device = anchor.device
        queue_slots = max_num_seqs * GROUPS_PER_BANK
        words, sort_bytes = torch.ops._C_cache_ops.hisparse_layer_lru_workspace(
            anchor, max_num_seqs
        )
        self.scratch = torch.empty(words, dtype=torch.int32, device=device)
        self.sort_temp = torch.empty(sort_bytes, dtype=torch.uint8, device=device)
        self.slot_hosts = torch.full(
            (queue_slots,), -1, dtype=torch.int32, device=device
        )
        self.slot_age = torch.zeros(queue_slots, dtype=torch.uint32, device=device)
        self.lru_queue = torch.arange(queue_slots, dtype=torch.int32, device=device)
        self.next_lru_queue = torch.empty_like(self.lru_queue)


def resolve(
    runtime: HiSparseRuntime,
    device_handle: HiSparseCacheHandle | None,
    reqs: torch.Tensor,
    valid_rows: torch.Tensor,
    source: torch.Tensor,
    topk: torch.Tensor,
    raw: torch.Tensor,
    output: torch.Tensor,
    valid_counts: torch.Tensor | None,
    shared_rows: slice,
    *,
    slots_per_bank: int = GROUPS_PER_BANK,
) -> bool:
    state = runtime.layer_hot_cache
    assert state is not None
    rows = topk.size(0)
    runtime._layer_pool_plan = None
    if (
        device_handle is None
        or device_handle.view is None
        or device_handle.all_context_pages_on_device
        or valid_counts is None
        or runtime.index_group.followers
        or shared_rows.start != 0
        or runtime.hot.block_size != PAGE_SIZE
        or device_handle.view.block_size != PAGE_SIZE
        or runtime.hot_buffer_stride != HOT_BUFFER_SIZE
        or topk.shape[1] != TOPK
        or not 0 < rows <= state.max_num_seqs
    ):
        invalidate_native_if_needed(runtime)
        return False

    w = getattr(runtime, "_layer_workspace", None)
    if w is None:
        w = runtime._layer_workspace = LayerLruWorkspace(topk, state.max_num_seqs)
    owners = getattr(runtime, "_layer_owners", None)
    if owners is None:
        owners = torch.zeros(
            (state.max_num_seqs, 3), dtype=torch.int32, device=runtime.device
        )
        runtime._layer_owners = owners
    group = runtime.index_group
    ss = group.shared_topk
    device_table = device_handle.block_table
    hot = runtime.hot_block_table
    plans = (
        ss.swap_host_physical_rows.view(-1)[: rows * PACKED_TOPK].view(
            rows, PACKED_TOPK
        ),
        ss.swap_device_physical_rows.view(-1)[: rows * PACKED_TOPK].view(
            rows, PACKED_TOPK
        ),
        ss.swap_counts[:rows],
    )
    args = (
        topk,
        reqs,
        runtime.request_state_indices,
        source,
        device_table,
        hot,
        valid_rows,
        state.host_epoch,
        state.leases,
        [w.slot_hosts, w.slot_age, w.lru_queue, w.next_lru_queue, owners],
        [raw, output, valid_counts, *plans],
        w.scratch,
        w.sort_temp,
        state.frame,
        runtime.hot.attention_block_stride,
        len(runtime.host_cache),
        slots_per_bank,
    )
    cache_ops = torch.ops._C_cache_ops
    cache_ops.hisparse_layer_lru(*args, state.step_error, group.swap_stats)
    w.lru_queue, w.next_lru_queue = w.next_lru_queue, w.lru_queue
    runtime._layer_used_shared_slots = True
    runtime._layer_pool_plan = plans
    return True


def invalidate_native_if_needed(runtime: HiSparseRuntime) -> None:
    if not getattr(runtime, "_layer_used_shared_slots", False):
        return
    # Native and shared metadata are separate, while their backing pages are reused.
    # Clear both views before the native resolver repopulates its rows.
    group = runtime.index_group
    group.device_global_indices.fill_(-1)
    group.lru_slots.copy_(group.lru_init.expand_as(group.lru_slots))
    runtime._layer_owners = None
    runtime._layer_used_shared_slots = False
