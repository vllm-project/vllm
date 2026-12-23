# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.forward_context import in_piecewise_cudagraph
from vllm.utils.torch_utils import current_stream
from vllm.v1.attention.backend import CommonAttentionMetadata, max_decode_query_len
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparsePrefillStagingPlan,
    HiSparseTopKResult,
    build_hisparse_prefill_staging_plan,
    create_hisparse_cache_handle,
    hisparse_staging_block_capacity,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )


class KVSource(Enum):
    HOT = auto()
    DEVICE = auto()
    STAGED = auto()


@dataclass(slots=True)
class HiSparsePrefill:
    """A shared staging plan and the table row for each local prefill token."""

    plan: HiSparsePrefillStagingPlan
    req_ids: torch.Tensor

    @classmethod
    def build(
        cls,
        cm: CommonAttentionMetadata,
        block_size: int,
        num_decodes: int,
        prefill_req_ids: torch.Tensor,
    ) -> HiSparsePrefill:
        lengths = cm.seq_lens_cpu_upper_bound
        assert lengths is not None
        requests = slice(num_decodes, cm.num_reqs)
        plan = build_hisparse_prefill_staging_plan(
            cm.block_table_tensor[requests],
            cm.seq_lens[requests],
            block_size,
            hisparse_staging_block_capacity(lengths[requests], block_size),
            first_request=num_decodes,
        )
        req_ids = prefill_req_ids - num_decodes if num_decodes else prefill_req_ids
        return cls(plan, req_ids)


class FP8PrefillChunk(Protocol):
    req_start_idx: int
    workspace_starts: torch.Tensor
    chunk_tot_seqlen: int


_Chunk = TypeVar("_Chunk", bound=FP8PrefillChunk)


class SparseMQAInput:
    """Query rows whose physical top-k indices address the same KV tensor."""

    def __init__(
        self, rows: slice, kv_cache: torch.Tensor, physical: HiSparseTopKResult
    ) -> None:
        self.rows = rows
        self.kv_cache = kv_cache
        self.topk, self.valid_counts = (
            physical if isinstance(physical, tuple) else (physical, None)
        )

    def select_query(self, q: torch.Tensor) -> torch.Tensor:
        return q if self.topk.shape[0] == q.shape[0] else q[self.rows]


@dataclass
class SparseMLAIndexGroup:
    """Layers that consume one sparse-indexer result."""

    logical_topk_indices: torch.Tensor
    physical_topk_indices: torch.Tensor
    valid_topk_counts: torch.Tensor
    side_stream: torch.Stream
    logical_topk_ready: torch.Event
    physical_topk_ready: torch.Event
    has_indexer: bool
    num_layers: int = 0

    def _current_stream(self) -> Any:
        return current_stream()

    def register_layer(
        self,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
        rows_per_unit: int = 1,
    ) -> int:
        layer_index = self.num_layers
        self.num_layers += 1
        return layer_index

    def set_logical_topk_ready(self, layer_index: int) -> None:
        if layer_index != 0 or not self.has_indexer:
            return
        # In piecewise cudagraph mode the consumer converts on the side stream
        # from an eager break; an event recorded inside a captured segment is
        # graph-local and any eager wait on it raises cudaErrorInvalidValue.
        # The convert side falls back to wait_stream there instead (and never
        # touches this event), so skip the record as well.
        if in_piecewise_cudagraph():
            return
        self.logical_topk_ready.record(self._current_stream())

    def prepare_for_batch(self, layer_index: int, attn_metadata: Any | None) -> None:
        pass

    def convert_logical_to_physical_topk(
        self,
        layer_index: int,
        logical_topk_indices: torch.Tensor,
        attn_metadata: Any,
        *,
        block_stride_rows: int | None,
        return_valid_counts: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Convert one index result once for all layers in this group."""
        return self._convert_once(
            layer_index,
            logical_topk_indices,
            attn_metadata.req_id_per_token[: logical_topk_indices.shape[0]],
            attn_metadata.block_table,
            attn_metadata.block_size,
            block_stride_rows=block_stride_rows,
            return_valid_counts=return_valid_counts,
            topk_start=attn_metadata.topk_start,
        )

    def _convert_once(
        self,
        layer_index: int,
        logical_topk_indices: torch.Tensor,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        *,
        block_stride_rows: int | None,
        return_valid_counts: bool,
        idx_mapping: torch.Tensor | None = None,
        topk_start: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # A mixed ShardQ step converts its token shard after the decode tokens,
        # into the rows after theirs, so the group keeps both conversions. A
        # DBO microbatch likewise converts into its own rows of the step.
        topk_start += dbo_current_ubatch_token_offset()
        rows = slice(topk_start, topk_start + logical_topk_indices.shape[0])
        if rows.stop > self.physical_topk_indices.shape[0]:
            return triton_convert_req_index_to_global_index(
                req_id_per_token,
                block_table,
                logical_topk_indices,
                BLOCK_SIZE=block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=logical_topk_indices.shape[1],
                return_valid_counts=return_valid_counts,
                idx_mapping=idx_mapping,
            )

        physical_topk_indices = self.physical_topk_indices[rows]
        valid_topk_counts = self.valid_topk_counts[rows]
        compute_stream = self._current_stream()
        if layer_index == 0:
            if self.has_indexer and not in_piecewise_cudagraph():
                self.side_stream.wait_event(self.logical_topk_ready)
            else:
                self.side_stream.wait_stream(compute_stream)
            with self.side_stream:
                triton_convert_req_index_to_global_index(
                    req_id_per_token,
                    block_table,
                    logical_topk_indices,
                    BLOCK_SIZE=block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=logical_topk_indices.shape[1],
                    return_valid_counts=return_valid_counts,
                    out=physical_topk_indices,
                    valid_counts_out=(
                        valid_topk_counts if return_valid_counts else None
                    ),
                    idx_mapping=idx_mapping,
                )
                self.physical_topk_ready.record(self.side_stream)
        compute_stream.wait_event(self.physical_topk_ready)

        if return_valid_counts:
            return physical_topk_indices, valid_topk_counts
        return physical_topk_indices


@dataclass
class HiSparseMLAIndexGroup(SparseMLAIndexGroup):
    """Sparse index group with per-layer host-backed KV caches."""

    caches: list[HiSparseCacheHandle] = field(default_factory=list)
    hisparse_group: Any | None = None
    prefill_stream: torch.Stream | None = None
    prefill_ready_events: list[torch.Event] = field(default_factory=list)

    def _current_stream(self) -> Any:
        return torch.accelerator.current_stream()

    def register_layer(
        self,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
        rows_per_unit: int = 1,
    ) -> int:
        assert vllm_config is not None
        assert row_width is not None
        assert kv_cache_dtype is not None
        layer_index = super().register_layer()
        if self.prefill_stream is None:
            self.prefill_stream = torch.Stream(device=self.logical_topk_indices.device)
        if kv_cache_dtype == "fp8_ds_mla":
            kv_dtype = torch.uint8
        else:
            from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

            kv_dtype = kv_cache_dtype_str_to_dtype(
                kv_cache_dtype, vllm_config.model_config
            )
        cache = create_hisparse_cache_handle(
            vllm_config,
            rows_per_unit * self.logical_topk_indices.shape[1],
            is_index_group_leader=layer_index == 0,
            row_width=row_width,
            kv_dtype=kv_dtype,
            index_group=self,
            rows_per_unit=rows_per_unit,
        )
        assert cache is not None
        self.caches.append(cache)
        cache.index_group_caches = self.caches
        self.prefill_ready_events.append(torch.Event())
        return layer_index

    def cache(self, layer_index: int) -> HiSparseCacheHandle:
        return self.caches[layer_index]

    def physical_kv_cache(self, layer_index: int) -> torch.Tensor:
        cache = self.cache(layer_index)
        return cache.runtime.hot.attention_cache

    def prepare_for_batch(self, layer_index: int, attn_metadata: Any | None) -> None:
        if layer_index == 0:
            self.cache(0).prepare_group_for_batch(attn_metadata)

    def convert_logical_to_physical_topk(
        self,
        layer_index: int,
        logical_topk_indices: torch.Tensor,
        attn_metadata: Any,
        *,
        block_stride_rows: int | None,
        return_valid_counts: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cache = self.cache(layer_index)
        num_tokens = logical_topk_indices.shape[0]
        req_id_per_token = attn_metadata.req_id_per_token[:num_tokens]
        if num_tokens > cache.runtime.max_swap_rows or (
            cache.all_context_pages_on_device
            and cache.forward.num_decode_tokens < cache.forward.num_actual_tokens
        ):
            # Prefill-sized batches do not fit the decode residency workspace.
            # Prefills that read from host are staged before reaching this path.
            assert cache.all_context_pages_on_device
            leader = self.cache(0)
            assert leader.view is not None and leader.block_table is not None
            return self._convert_once(
                layer_index,
                logical_topk_indices,
                req_id_per_token,
                leader.block_table,
                leader.view.block_size,
                block_stride_rows=leader.view.attention_block_stride,
                return_valid_counts=return_valid_counts,
                idx_mapping=leader.runtime.request_state_indices,
                topk_start=attn_metadata.topk_start,
            )
        host_block_table = cache.host_block_table
        assert host_block_table is not None
        return cache.resolve_residency(
            req_id_per_token,
            block_table=host_block_table,
            logical_topk_indices=logical_topk_indices,
            block_size=attn_metadata.block_size,
            return_valid_counts=return_valid_counts,
            num_valid_rows=attn_metadata.query_start_loc[-1:],
        )

    def kv_batches(
        self, layer_index: int, num_tokens: int, num_decode: int
    ) -> Iterator[tuple[slice, KVSource]]:
        if num_decode >= num_tokens:
            yield slice(0, num_tokens), KVSource.HOT
        elif self.cache(layer_index).all_context_pages_on_device:
            yield slice(0, num_tokens), KVSource.DEVICE
        else:
            if num_decode:
                yield slice(0, num_decode), KVSource.HOT
            yield slice(num_decode, num_tokens), KVSource.STAGED

    def device_pages(
        self, layer_index: int, num_reqs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return resident pages and their table in request order."""
        cache = self.cache(layer_index)
        state_indices = cache.runtime.request_state_indices
        assert cache.view is not None and cache.block_table is not None
        assert state_indices is not None
        return cache.view.cache, cache.block_table[state_indices[:num_reqs]]

    def hot_unit_pages(self, layer_index: int) -> torch.Tensor:
        runtime = self.cache(layer_index).runtime
        return runtime.hot_units.view(-1, runtime.rows_per_unit, runtime.row_width)

    def mqa_inputs(
        self,
        layer_index: int,
        topk: torch.Tensor,
        attn_metadata: SparseMLACommonMetadata,
        *,
        return_valid_counts: bool = True,
    ) -> Iterator[SparseMQAInput]:
        for rows, source in self.kv_batches(
            layer_index, topk.shape[0], attn_metadata.num_decode_tokens
        ):
            indices = topk if rows.stop - rows.start == topk.shape[0] else topk[rows]
            if source is not KVSource.STAGED:
                physical = self.convert_logical_to_physical_topk(
                    layer_index,
                    indices,
                    attn_metadata,
                    block_stride_rows=None,
                    return_valid_counts=return_valid_counts,
                )
                kv_cache = self.physical_kv_cache(layer_index)
            else:
                kv_cache, table, req_ids = self.stage_prefill_rows(
                    layer_index, attn_metadata.hisparse_prefill
                )
                physical = triton_convert_req_index_to_global_index(
                    req_ids,
                    table,
                    indices,
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=topk.shape[1],
                    return_valid_counts=return_valid_counts,
                )
            yield SparseMQAInput(rows, kv_cache, physical)

    def stage_prefill_rows(
        self, layer_index: int, prefill: HiSparsePrefill | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert prefill is not None
        cache = self.cache(layer_index)
        runtime = cache.runtime
        plan = prefill.plan
        host_rows = runtime.host_cache.view(-1, plan.block_size, runtime.row_width)
        return (
            cache.stage_prefill_rows(host_rows, plan),
            plan.block_table,
            prefill.req_ids,
        )

    def prefetch_fp8_kv(
        self,
        layer_index: int,
        plan: HiSparsePrefillStagingPlan,
        workspace: torch.Tensor,
        chunks: Sequence[_Chunk],
    ) -> Iterator[tuple[_Chunk, torch.Tensor]]:
        """Start the first gather now and wait only when its KV is consumed."""
        cache = self.cache(layer_index)
        cache.ensure_prefill_gpu_sources(plan)
        stream = self.prefill_stream
        ready = self.prefill_ready_events[layer_index]
        assert stream is not None and cache.view is not None
        assert plan.gpu_row_ids is not None
        device_cache = cache.view.cache

        def gather(chunk: FP8PrefillChunk) -> torch.Tensor:
            start = chunk.req_start_idx
            size = len(chunk.workspace_starts)
            dst = workspace[: chunk.chunk_tot_seqlen]
            stream.wait_stream(self._current_stream())
            with stream:
                ops.cp_gather_and_upconvert_fp8_kv_cache(
                    device_cache,
                    dst,
                    plan.block_table[start : start + size],
                    chunk.workspace_starts,
                    size,
                    host_cache=cache.runtime.host_cache,
                    host_row_ids=plan.row_ids,
                    device_row_ids=plan.gpu_row_ids,
                )
                ready.record(stream)
            return dst

        first = gather(chunks[0])

        def consume() -> Iterator[tuple[_Chunk, torch.Tensor]]:
            # All chunks reuse the same workspace. Queue the next gather
            # only after the caller has enqueued the previous attention.
            for i, chunk in enumerate(chunks):
                kv = first if i == 0 else gather(chunk)
                ready.wait()
                yield chunk, kv

        return consume()


class SparseMLAIndexGroupBuilder:
    """Assign sparse MLA layers to their index-producing layer."""

    def __init__(
        self,
        logical_topk_indices: torch.Tensor,
        max_decode_rows: int | None = None,
        ubatch_rows: bool = False,
    ) -> None:
        self.logical_topk_indices = logical_topk_indices
        # Whether each microbatch reads and writes its own rows of the logical
        # buffer. Requires the model to write it through the impl's
        # `topk_indices_buffer`.
        self.ubatch_rows = ubatch_rows
        self.max_decode_rows = (
            logical_topk_indices.shape[0]
            if max_decode_rows is None
            else max_decode_rows
        )
        self.current_group: SparseMLAIndexGroup | None = None

    def register_layer(
        self,
        is_index_producing_layer: bool,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
        rows_per_unit: int = 1,
    ) -> tuple[SparseMLAIndexGroup, int]:
        if is_index_producing_layer or self.current_group is None:
            group_cls = (
                HiSparseMLAIndexGroup
                if vllm_config is not None
                and vllm_config.attention_config.hisparse_config is not None
                else SparseMLAIndexGroup
            )
            workspace_rows = self.max_decode_rows
            physical_topk_indices = torch.empty(
                (workspace_rows + 1, self.logical_topk_indices.shape[1]),
                dtype=self.logical_topk_indices.dtype,
                device=self.logical_topk_indices.device,
            )
            self.current_group = group_cls(
                logical_topk_indices=self.logical_topk_indices,
                physical_topk_indices=physical_topk_indices,
                valid_topk_counts=torch.empty(
                    workspace_rows + 1,
                    dtype=torch.int32,
                    device=self.logical_topk_indices.device,
                ),
                side_stream=torch.Stream(device=self.logical_topk_indices.device),
                logical_topk_ready=torch.Event(),
                physical_topk_ready=torch.Event(),
                has_indexer=is_index_producing_layer,
            )
        group = self.current_group
        group_index = group.register_layer(
            vllm_config,
            row_width=row_width,
            kv_cache_dtype=kv_cache_dtype,
            rows_per_unit=rows_per_unit,
        )
        return group, group_index


def get_sparse_mla_index_group_max_rows(vllm_config: VllmConfig) -> int:
    scheduler_config = vllm_config.scheduler_config
    return min(
        scheduler_config.max_num_batched_tokens,
        scheduler_config.max_num_seqs * max_decode_query_len(vllm_config),
    )
