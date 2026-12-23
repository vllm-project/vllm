# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse support for NVIDIA Qwen4Exp QSA.

HiSparse hands the QSA kernels the same inputs as the non-HiSparse path:
compressed block IDs, query positions and a block table over a paged K/V
cache. Prefill reads a device or staged paged cache directly. Decode keeps
each selected block (and the open group's tail) resident as one
`compress_ratio`-row unit of the hot buffer and relabels every decode row to
attend virtual blocks `0..block_topk` (the tail last) through a per-row table
of those hot units, with a page size of `compress_ratio`.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import cast

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import CommonAttentionMetadata, max_decode_query_len
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
    HiSparseRuntime,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.workspace import current_workspace_manager

from .ops.qsa_nvfp4 import (
    QSAPrimTSMetadata,
    build_qsa_nvfp4_primts_metadata,
    qsa_nvfp4_max_workspace_size,
)
from .qsa_metadata import (
    QSAPagedRows,
    Qwen4ExpQSANvidiaMetadata,
    Qwen4ExpQSANvidiaMetadataBuilder,
)


@triton.jit
def _relabel_qsa_decode_kernel(
    block_indices_ptr,
    positions_ptr,
    token_to_req_ptr,
    seq_lens_ptr,
    logical_units_ptr,
    virtual_blocks_ptr,
    virtual_positions_ptr,
    virtual_seq_lens_ptr,
    stride_blocks_row,
    stride_units_row,
    stride_virtual_row,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMNS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    position = tl.load(positions_ptr + row)
    seq_len = tl.maximum(position + 1, 0)
    visible = seq_len // COMPRESS_RATIO
    tail = seq_len - visible * COMPRESS_RATIO
    columns = tl.arange(0, COLUMNS)
    blocks = tl.load(
        block_indices_ptr + row * stride_blocks_row + columns,
        mask=columns < tl.minimum(visible, BLOCK_TOPK),
        other=-1,
    )
    tail_unit = tl.where(tail > 0, visible, -1)
    tl.store(
        logical_units_ptr + row * stride_units_row + columns,
        tl.where(columns == BLOCK_TOPK, tail_unit, blocks).to(tl.int32),
        mask=columns <= BLOCK_TOPK,
    )
    tl.store(
        virtual_blocks_ptr + row * stride_virtual_row + columns,
        tl.where(blocks >= 0, columns, -1).to(tl.int32),
        mask=columns < BLOCK_TOPK,
    )
    virtual_seq_len = BLOCK_TOPK * COMPRESS_RATIO + tail
    tl.store(
        virtual_positions_ptr + row, tl.where(position < 0, -1, virtual_seq_len - 1)
    )
    # The request's later decode rows may already have written past this
    # row's position; only rows the request has not written get cleared.
    request = tl.load(token_to_req_ptr + row)
    request_seq_len = tl.load(
        seq_lens_ptr + tl.maximum(request, 0), mask=request >= 0, other=0
    )
    written = tl.minimum(
        tl.maximum(request_seq_len - visible * COMPRESS_RATIO, 0), COMPRESS_RATIO
    )
    tl.store(
        virtual_seq_lens_ptr + row,
        (BLOCK_TOPK * COMPRESS_RATIO + tl.where(tail > 0, written, 0)).to(tl.int32),
    )


@dataclass
class QSADecodeRows:
    """Relabeled decode inputs, shared by every QSA layer (each layer consumes
    them before the next writes them)."""

    block_indices: torch.Tensor
    positions: torch.Tensor
    seq_lens: torch.Tensor
    token_to_req: torch.Tensor

    @classmethod
    def empty(
        cls, max_rows: int, block_topk: int, device: torch.device
    ) -> "QSADecodeRows":
        return cls(
            torch.empty(max_rows, block_topk, dtype=torch.int32, device=device),
            torch.empty(max_rows, dtype=torch.int64, device=device),
            torch.empty(max_rows, dtype=torch.int32, device=device),
            torch.arange(max_rows, dtype=torch.int32, device=device),
        )


def relabel_qsa_decode_rows(
    block_indices: torch.Tensor,
    positions: torch.Tensor,
    token_to_req: torch.Tensor,
    seq_lens: torch.Tensor,
    compress_ratio: int,
    logical_units: torch.Tensor,
    out: QSADecodeRows,
) -> None:
    """Relabel each row to attend virtual blocks `0..block_topk` in order.

    Writes each row's logical units (its selected blocks, then its open
    group's tail block, -1 where none) to `logical_units`, and to `out` the
    virtual block IDs, positions and lengths that select the same tokens
    through a table mapping virtual block `j` to logical unit `j`.
    """
    num_rows, block_topk = block_indices.shape
    assert logical_units.shape == (num_rows, block_topk + 1)
    assert block_indices.stride(1) == logical_units.stride(1) == 1
    _relabel_qsa_decode_kernel[(num_rows,)](
        block_indices,
        positions,
        token_to_req,
        seq_lens,
        logical_units,
        out.block_indices,
        out.positions,
        out.seq_lens,
        block_indices.stride(0),
        logical_units.stride(0),
        out.block_indices.stride(0),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMNS=triton.next_power_of_2(block_topk + 1),
    )


def build_qsa_hisparse_index_group(
    vllm_config: VllmConfig,
    block_topk: int,
    compress_ratio: int,
    *,
    row_width: int,
    kv_cache_dtype: str,
    device: torch.device,
) -> HiSparseMLAIndexGroup | None:
    """Create the per-layer HiSparse index group, resident in block units."""
    if vllm_config.attention_config.hisparse_config is None:
        return None
    max_rows = get_sparse_mla_index_group_max_rows(vllm_config)
    logical_units = torch.empty(
        max_rows, block_topk + 1, dtype=torch.int32, device=device
    )
    group, _ = SparseMLAIndexGroupBuilder(logical_units, max_rows).register_layer(
        True,
        vllm_config,
        row_width=row_width,
        kv_cache_dtype=kv_cache_dtype,
        rows_per_unit=compress_ratio,
    )
    assert isinstance(group, HiSparseMLAIndexGroup)
    return group


@dataclass
class Qwen4ExpQSAHiSparsePrefillMetadata:
    host_staging_plan: HiSparsePrefillStagingPlan
    # PrimTS over the prefill rows alone (SM100 NVFP4).
    nvfp4_primts: QSAPrimTSMetadata | None


@dataclass(kw_only=True)
class Qwen4ExpQSAHiSparseMetadata(Qwen4ExpQSANvidiaMetadata):
    """The batch fields `HiSparseMLAIndexGroup` reads."""

    num_reqs: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: Qwen4ExpQSAHiSparsePrefillMetadata | None
    decode_rows: QSADecodeRows
    # PrimTS over the relabeled decode rows (SM100 NVFP4).
    decode_nvfp4_primts: QSAPrimTSMetadata | None = None
    topk_start: int = 0


_DECODE_PRIMTS_WORKSPACE = "qsa_nvfp4_primts_hisparse_decode_workspace"


class Qwen4ExpQSAHiSparseMetadataBuilder(Qwen4ExpQSANvidiaMetadataBuilder):
    """Add the batch fields HiSparse reads and its decode/prefill PrimTS plans."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.decode_rows = QSADecodeRows.empty(
            get_sparse_mla_index_group_max_rows(vllm_config), self.block_topk, device
        )
        self.use_primts = self.is_nvfp4 and (
            current_platform.is_device_capability_family(100)
        )
        if not self.use_primts:
            return
        scheduler_config = vllm_config.scheduler_config
        # Every relabeled decode row is its own one-row request.
        self._decode_ws_bytes = qsa_nvfp4_max_workspace_size(
            scheduler_config.max_num_batched_tokens,
            scheduler_config.max_num_seqs * max_decode_query_len(vllm_config),
            1,
            vllm_config.compilation_config.cudagraph_capture_sizes or [],
            self.num_heads,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
            self.block_size,
            (self.block_topk + 1) * self.block_size,
            self.block_topk,
            self.block_size,
            device,
        )
        self._decode_workspace()

    def _decode_workspace(self) -> torch.Tensor:
        return current_workspace_manager().get_persistent(
            _DECODE_PRIMTS_WORKSPACE,
            (self._decode_ws_bytes,),
            torch.uint8,
            zero_init=True,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSAHiSparseMetadata:
        cm = common_attn_metadata
        metadata = super().build(common_prefix_len, cm, fast_build)
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        spec = cast(AttentionSpec, self.kv_cache_spec)
        block_size = spec.block_size
        decode_primts = None
        if self.use_primts and num_decode_tokens:
            decode_primts = build_qsa_nvfp4_primts_metadata(
                list(range(num_decode_tokens + 1)),
                self.num_heads,
                spec.num_kv_heads,
                spec.head_size,
                self.block_size,
                (self.block_topk + 1) * self.block_size,
                self.block_topk,
                self.block_size,
                self.device,
                False,
                self.eager_plan_limit,
                self.prefill_plan_limit,
                workspace_buffer=self._decode_workspace(),
                cache_group=tuple(self.layer_names),
            )
        prefill = None
        if num_decodes < cm.num_reqs:
            seq_lens_cpu = cm.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill_primts = None
            if self.use_primts:
                query_offsets = cm.query_start_loc_cpu[num_decodes : cm.num_reqs + 1]
                assert metadata.nvfp4_primts is not None
                prefill_primts = build_qsa_nvfp4_primts_metadata(
                    (query_offsets - num_decode_tokens).tolist(),
                    self.num_heads,
                    spec.num_kv_heads,
                    spec.head_size,
                    block_size,
                    self.max_seq_len_kv,
                    self.block_topk,
                    self.block_size,
                    self.device,
                    True,
                    self.eager_plan_limit,
                    self.prefill_plan_limit,
                    num_tokens=cm.num_actual_tokens - num_decode_tokens,
                    cache_group=tuple(self.layer_names),
                    workspace_buffer=metadata.nvfp4_primts.workspace_buffer,
                )
            prefill = Qwen4ExpQSAHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    cm.block_table_tensor[num_decodes:],
                    cm.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(
                        seq_lens_cpu[num_decodes:], block_size
                    ),
                    first_request=num_decodes,
                ),
                prefill_primts,
            )
        return Qwen4ExpQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=cm.num_reqs,
            block_size=block_size,
            req_id_per_token=cm.token_to_req_indices(self.token_to_req_buffer),
            query_start_loc=cm.query_start_loc,
            prefill=prefill,
            decode_rows=self.decode_rows,
            decode_nvfp4_primts=decode_primts,
        )


def _decode_pages(runtime: HiSparseRuntime) -> torch.Tensor:
    return runtime.hot_units.view(-1, runtime.rows_per_unit, runtime.row_width)


def hisparse_decode_paged_cache(
    owner: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The paged K/V view and block table used for decode warmup."""
    runtime = owner.index_group.cache(0).runtime
    return (
        owner.impl.kv_view(_decode_pages(runtime)),
        runtime.index_group.shared_topk.physical_topk_indices,
    )


def _paged_metadata(
    metadata: Qwen4ExpQSANvidiaMetadata, block_table: torch.Tensor, page_size: int
) -> Qwen4ExpQSANvidiaMetadata:
    """Bound the FlashInfer plans' KV length by the table they read."""
    kv_len = block_table.shape[1] * page_size
    primts = metadata.nvfp4_primts
    if primts is not None and kv_len < primts.max_seq_len:
        primts = replace(primts, max_seq_len=kv_len)
    prefill = metadata.flashinfer_prefill
    if prefill is not None and kv_len < prefill.max_seq_len_kv:
        prefill = replace(prefill, max_seq_len_kv=kv_len)
    return replace(
        metadata,
        block_table=block_table,
        nvfp4_primts=primts,
        flashinfer_prefill=prefill,
    )


def hisparse_qsa_inputs(
    group: HiSparseMLAIndexGroup,
    rows: QSAPagedRows,
    metadata: Qwen4ExpQSAHiSparseMetadata,
) -> Iterator[tuple[QSAPagedRows, torch.Tensor, Qwen4ExpQSANvidiaMetadata]]:
    """Map each KV batch to QSA's paged block IDs and query positions."""
    cache = group.cache(0)
    runtime = cache.runtime
    for span, staged in group.kv_batches(0, rows.query.shape[0], metadata):
        if staged is not None:
            assert metadata.prefill is not None and metadata.seq_lens is not None
            prefill = replace(
                metadata,
                seq_lens=metadata.seq_lens[metadata.num_decodes :],
                num_decodes=0,
                num_decode_tokens=0,
                nvfp4_primts=metadata.prefill.nvfp4_primts,
            )
            yield (
                replace(rows[span], token_to_req=staged.req_ids),
                staged.kv_cache,
                _paged_metadata(prefill, staged.block_table, metadata.block_size),
            )
        elif span.stop > metadata.num_decode_tokens:
            state_indices = runtime.request_state_indices
            assert cache.view is not None and cache.block_table is not None
            assert state_indices is not None
            table = cache.block_table[state_indices[: metadata.num_reqs]]
            yield (
                rows,
                cache.view.cache,
                _paged_metadata(metadata, table, cache.view.block_size),
            )
        else:
            decode = rows[span]
            logical_units = group.logical_topk_indices[span]
            assert metadata.seq_lens is not None
            decode_rows = metadata.decode_rows
            relabel_qsa_decode_rows(
                decode.block_indices,
                decode.positions,
                decode.token_to_req,
                metadata.seq_lens,
                runtime.rows_per_unit,
                logical_units,
                decode_rows,
            )
            group.set_logical_topk_ready(0)
            assert span.stop <= runtime.max_swap_rows
            hot_units = group.convert_logical_to_physical_topk(
                0,
                logical_units,
                metadata,
                block_stride_rows=None,
                return_valid_counts=False,
            )
            assert isinstance(hot_units, torch.Tensor)
            yield (
                replace(
                    decode,
                    block_indices=decode_rows.block_indices[span],
                    positions=decode_rows.positions[span],
                    token_to_req=decode_rows.token_to_req[span],
                ),
                _decode_pages(runtime),
                replace(
                    metadata,
                    block_table=hot_units,
                    seq_lens=decode_rows.seq_lens[span],
                    num_decodes=span.stop,
                    num_decode_tokens=span.stop,
                    flashinfer_prefill=None,
                    nvfp4_primts=metadata.decode_nvfp4_primts,
                ),
            )
