# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.forward_context import in_piecewise_cudagraph
from vllm.utils.torch_utils import current_stream, new_unpooled_stream
from vllm.v1.attention.backend import max_decode_tokens
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparseTopKResult,
    KVSource,
    create_hisparse_cache_handle,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )


def _select_rows(tensor: torch.Tensor, rows: slice) -> torch.Tensor:
    if rows.start == 0 and rows.stop == tensor.shape[0]:
        return tensor
    return tensor[rows]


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
        return _select_rows(q, self.rows)

    def split_at(self, boundary: int) -> Iterator[SparseMQAInput]:
        if not self.rows.start < boundary < self.rows.stop:
            yield self
            return
        for rows in (slice(self.rows.start, boundary), slice(boundary, self.rows.stop)):
            local = slice(rows.start - self.rows.start, rows.stop - self.rows.start)
            indices = self.topk[local]
            counts = self.valid_counts
            yield SparseMQAInput(
                rows,
                self.kv_cache,
                indices if counts is None else (indices, counts[local]),
            )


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
    kv_cache_dtype: str | None = None

    def _current_stream(self) -> Any:
        return current_stream()

    def register_layer(
        self,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> int:
        # Layers share the converted physical top-k indices.
        if kv_cache_dtype not in (None, self.kv_cache_dtype):
            if self.kv_cache_dtype is not None:
                raise ValueError(
                    "Sparse MLA layers sharing top-k indices must use the same "
                    f"KV cache dtype, got {self.kv_cache_dtype!r} and "
                    f"{kv_cache_dtype!r}."
                )
            self.kv_cache_dtype = kv_cache_dtype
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

    def _current_stream(self) -> Any:
        return torch.accelerator.current_stream()

    def register_layer(
        self,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> int:
        assert vllm_config is not None
        assert row_width is not None
        assert kv_cache_dtype is not None
        layer_index = super().register_layer(
            vllm_config, row_width=row_width, kv_cache_dtype=kv_cache_dtype
        )
        if kv_cache_dtype == "fp8_ds_mla":
            kv_dtype = torch.uint8
        else:
            from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

            kv_dtype = kv_cache_dtype_str_to_dtype(
                kv_cache_dtype, vllm_config.model_config
            )
        cache = create_hisparse_cache_handle(
            vllm_config,
            self.logical_topk_indices.shape[1],
            row_width=row_width,
            kv_dtype=kv_dtype,
            group_leader=self.caches[0] if self.caches else None,
            copy_stream=self.side_stream,
            logical_topk_ready=self.logical_topk_ready if self.has_indexer else None,
            device=self.logical_topk_indices.device,
        )
        assert cache is not None
        self.caches.append(cache)
        return layer_index

    def cache(self, layer_index: int) -> HiSparseCacheHandle:
        return self.caches[layer_index]

    def prepare_for_batch(self, layer_index: int, attn_metadata: Any | None) -> None:
        if layer_index == 0:
            self.cache(0).prepare_group_for_batch(attn_metadata)

    def mqa_inputs(
        self,
        layer_index: int,
        topk: torch.Tensor,
        attn_metadata: SparseMLACommonMetadata,
        *,
        return_valid_counts: bool = True,
    ) -> Iterator[SparseMQAInput]:
        cache = self.cache(layer_index)
        for rows, source in cache.kv_batches(
            topk.shape[0], attn_metadata.num_decode_tokens
        ):
            indices = _select_rows(topk, rows)
            if source is KVSource.HOT:
                kv_cache = cache.attention_cache
                physical = cache.resolve_hot(
                    indices, attn_metadata, return_valid_counts=return_valid_counts
                )
            elif source is KVSource.DEVICE:
                pages = cache.device_pages()
                kv_cache = pages.view.attention_cache
                physical = self._convert_once(
                    layer_index,
                    indices,
                    attn_metadata.req_id_per_token[rows],
                    pages.block_table,
                    pages.view.block_size,
                    block_stride_rows=pages.view.attention_block_stride,
                    return_valid_counts=return_valid_counts,
                    idx_mapping=pages.state_indices,
                    topk_start=attn_metadata.topk_start,
                )
            else:
                prefill = attn_metadata.hisparse_prefill
                assert prefill is not None
                kv_cache = cache.stage_prefill_rows(prefill)
                physical = triton_convert_req_index_to_global_index(
                    prefill.req_ids,
                    prefill.plan.block_table,
                    indices,
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=topk.shape[1],
                    return_valid_counts=return_valid_counts,
                )
            yield SparseMQAInput(rows, kv_cache, physical)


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
                side_stream=new_unpooled_stream(self.logical_topk_indices.device),
                logical_topk_ready=torch.Event(),
                physical_topk_ready=torch.Event(),
                has_indexer=is_index_producing_layer,
            )
        group = self.current_group
        group_index = group.register_layer(
            vllm_config,
            row_width=row_width,
            kv_cache_dtype=kv_cache_dtype,
        )
        return group, group_index


def get_sparse_mla_index_group_max_rows(vllm_config: VllmConfig) -> int:
    return max_decode_tokens(vllm_config)
