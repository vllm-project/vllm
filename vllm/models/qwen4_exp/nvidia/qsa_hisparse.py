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

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import CommonAttentionMetadata, max_decode_query_len
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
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

if TYPE_CHECKING:
    from .qsa import Qwen4ExpQSAImpl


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
    attended_units: torch.Tensor | None = None

    @classmethod
    def empty(
        cls,
        max_rows: int,
        block_topk: int,
        device: torch.device,
        *,
        allocate_attended_units: bool = False,
    ) -> "QSADecodeRows":
        return cls(
            torch.empty(max_rows, block_topk, dtype=torch.int32, device=device),
            torch.empty(max_rows, dtype=torch.int64, device=device),
            torch.empty(max_rows, dtype=torch.int32, device=device),
            torch.arange(max_rows, dtype=torch.int32, device=device),
            (
                torch.empty(max_rows, block_topk + 1, dtype=torch.int32, device=device)
                if allocate_attended_units
                else None
            ),
        )


def get_qsa_stridekv_extra_units(vllm_config: VllmConfig, compress_ratio: int) -> int:
    """Extra local-window compressed units needed between StrideKV refreshes."""
    hisparse_cfg = vllm_config.attention_config.hisparse_config
    if hisparse_cfg is None or hisparse_cfg.retrieve_stride <= 1:
        return 0
    return cdiv(
        max_decode_query_len(vllm_config) * hisparse_cfg.retrieve_stride - 1,
        compress_ratio,
    )


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "max_num_reqs",
        "dev_num_blocks",
        "attention_block_stride",
    ]
)
def _stridekv_qsa_slots_kernel(
    resolved_units_ptr,
    positions_ptr,
    token_to_req_ptr,
    seq_lens_ptr,
    state_indices_ptr,
    req_reuse_mask_ptr,
    cached_slots_ptr,
    cached_visible_ptr,
    device_bt_ptr,
    attended_units_ptr,
    virtual_blocks_ptr,
    virtual_positions_ptr,
    virtual_seq_lens_ptr,
    stride_resolved_row,
    stride_cached_row,
    stride_dev_bt_row,
    stride_attended_row,
    stride_virtual_row,
    num_reqs,
    max_num_reqs,
    dev_num_blocks,
    attention_block_stride,
    BLOCK_TOPK: tl.constexpr,
    EXTRA_UNITS: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    DEV_UNITS_PER_BLOCK: tl.constexpr,
    COLUMNS: tl.constexpr,
    ALL_REUSE: tl.constexpr,
) -> None:
    VIRTUAL_TOPK: tl.constexpr = BLOCK_TOPK + EXTRA_UNITS
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    position = tl.load(positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    req_valid = (request >= 0) & (request < num_reqs)
    state_row = tl.load(state_indices_ptr + request, mask=req_valid, other=-1)
    valid_row = (
        req_valid & (state_row >= 0) & (state_row < max_num_reqs) & (position >= 0)
    )
    state_row_i64 = tl.maximum(state_row, 0).to(tl.int64)

    seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
    visible_cur = seq_len // COMPRESS_RATIO
    tail = seq_len - visible_cur * COMPRESS_RATIO

    cols = tl.arange(0, COLUMNS)
    is_hist = cols < BLOCK_TOPK
    is_extra = (cols >= BLOCK_TOPK) & (cols < VIRTUAL_TOPK)

    if ALL_REUSE:
        is_reuse = valid_row
    else:
        reuse_flag = tl.load(req_reuse_mask_ptr + request, mask=req_valid, other=0)
        is_reuse = valid_row & (reuse_flag != 0)
        is_retrieve = valid_row & (~is_reuse)

        ret_hist = tl.load(
            resolved_units_ptr + row_i64 * stride_resolved_row + cols,
            mask=is_retrieve & is_hist,
            other=-1,
        )
        tl.store(
            cached_slots_ptr + state_row_i64 * stride_cached_row + cols,
            ret_hist,
            mask=is_retrieve & is_hist,
        )
        tl.store(
            cached_visible_ptr + state_row_i64,
            visible_cur.to(tl.int32),
            mask=is_retrieve,
        )
        ret_tail = tl.load(
            resolved_units_ptr + row_i64 * stride_resolved_row + BLOCK_TOPK,
            mask=is_retrieve,
            other=-1,
        )

    visible_0 = tl.load(cached_visible_ptr + state_row_i64, mask=is_reuse, other=0)
    num_new_full = tl.minimum(tl.maximum(visible_cur - visible_0, 0), EXTRA_UNITS)
    reuse_hist = tl.load(
        cached_slots_ptr + state_row_i64 * stride_cached_row + cols,
        mask=is_reuse & is_hist,
        other=-1,
    )
    extra_k = cols - BLOCK_TOPK
    extra_active = is_reuse & is_extra & (extra_k < num_new_full)
    u = visible_0 + extra_k
    dev_blk_idx = u // DEV_UNITS_PER_BLOCK
    unit_in_blk = u % DEV_UNITS_PER_BLOCK
    extra_in_bounds = extra_active & (u >= 0) & (dev_blk_idx < dev_num_blocks)
    dev_phys_blk = tl.load(
        device_bt_ptr + state_row_i64 * stride_dev_bt_row + dev_blk_idx,
        mask=extra_in_bounds,
        other=0,
    )
    extra_phys = tl.where(
        extra_in_bounds & (dev_phys_blk > 0),
        (dev_phys_blk.to(tl.int64) * attention_block_stride + unit_in_blk).to(tl.int32),
        -1,
    )
    reuse_attended = tl.where(is_reuse, tl.where(is_hist, reuse_hist, extra_phys), -1)
    tail_blk_idx = visible_cur // DEV_UNITS_PER_BLOCK
    tail_unit_off = visible_cur % DEV_UNITS_PER_BLOCK
    tail_in_bounds = (
        is_reuse & (tail > 0) & (visible_cur >= 0) & (tail_blk_idx < dev_num_blocks)
    )
    tail_dev_blk = tl.load(
        device_bt_ptr + state_row_i64 * stride_dev_bt_row + tail_blk_idx,
        mask=tail_in_bounds,
        other=0,
    )
    reuse_tail = tl.where(
        tail_in_bounds & (tail_dev_blk > 0),
        (tail_dev_blk.to(tl.int64) * attention_block_stride + tail_unit_off).to(
            tl.int32
        ),
        -1,
    )
    if ALL_REUSE:
        attended = reuse_attended
        tail_phys = reuse_tail
    else:
        attended = tl.where(
            is_retrieve, tl.where(is_hist, ret_hist, -1), reuse_attended
        )
        tail_phys = tl.where(is_retrieve, ret_tail, reuse_tail)

    tl.store(
        attended_units_ptr + row_i64 * stride_attended_row + cols,
        attended.to(tl.int32),
        mask=cols < VIRTUAL_TOPK,
    )
    tl.store(
        attended_units_ptr + row_i64 * stride_attended_row + VIRTUAL_TOPK,
        tail_phys.to(tl.int32),
    )
    v_blocks = tl.where((cols < VIRTUAL_TOPK) & (attended >= 0), cols, -1).to(tl.int32)
    tl.store(
        virtual_blocks_ptr + row_i64 * stride_virtual_row + cols,
        v_blocks,
        mask=cols < VIRTUAL_TOPK,
    )
    virtual_seq_len = VIRTUAL_TOPK * COMPRESS_RATIO + tail
    tl.store(
        virtual_positions_ptr + row,
        tl.where(position < 0, -1, virtual_seq_len - 1).to(tl.int64),
    )
    req_seq_len = tl.load(
        seq_lens_ptr + tl.maximum(request, 0), mask=req_valid, other=0
    )
    written = tl.minimum(
        tl.maximum(req_seq_len - visible_cur * COMPRESS_RATIO, 0), COMPRESS_RATIO
    )
    tl.store(
        virtual_seq_lens_ptr + row,
        (VIRTUAL_TOPK * COMPRESS_RATIO + tl.where(tail > 0, written, 0)).to(tl.int32),
    )


def apply_stridekv_qsa_decode_rows(
    *,
    resolved_units: torch.Tensor,
    positions: torch.Tensor,
    token_to_req: torch.Tensor,
    seq_lens: torch.Tensor,
    request_state_indices: torch.Tensor,
    req_reuse_mask: torch.Tensor,
    cached_physical_slots: torch.Tensor,
    cached_visible_units: torch.Tensor,
    device_block_table: torch.Tensor,
    attended_units: torch.Tensor,
    out: QSADecodeRows,
    block_topk: int,
    extra_units: int,
    compress_ratio: int,
    dev_units_per_block: int,
    attention_block_stride: int,
    num_reqs: int,
    all_reuse: bool,
) -> None:
    """Snapshot Retrieve slots or materialize Reuse slots with local tail units."""
    num_rows = positions.shape[0]
    virtual_topk = block_topk + extra_units
    assert attended_units.shape == (num_rows, virtual_topk + 1)
    assert out.block_indices.shape[1] == virtual_topk
    _stridekv_qsa_slots_kernel[(num_rows,)](
        resolved_units,
        positions,
        token_to_req,
        seq_lens,
        request_state_indices,
        req_reuse_mask,
        cached_physical_slots,
        cached_visible_units,
        device_block_table,
        attended_units,
        out.block_indices,
        out.positions,
        out.seq_lens,
        resolved_units.stride(0),
        cached_physical_slots.stride(0),
        device_block_table.stride(0),
        attended_units.stride(0),
        out.block_indices.stride(0),
        num_reqs,
        cached_physical_slots.shape[0],
        device_block_table.shape[1],
        attention_block_stride,
        BLOCK_TOPK=block_topk,
        EXTRA_UNITS=extra_units,
        COMPRESS_RATIO=compress_ratio,
        DEV_UNITS_PER_BLOCK=dev_units_per_block,
        COLUMNS=triton.next_power_of_2(virtual_topk),
        ALL_REUSE=all_reuse,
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
        self.extra_units = get_qsa_stridekv_extra_units(vllm_config, self.block_size)
        self.virtual_block_topk = self.block_topk + self.extra_units
        self.decode_rows = QSADecodeRows.empty(
            get_sparse_mla_index_group_max_rows(vllm_config),
            self.virtual_block_topk,
            device,
            allocate_attended_units=self.extra_units > 0,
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
            (self.virtual_block_topk + 1) * self.block_size,
            self.virtual_block_topk,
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
                (self.virtual_block_topk + 1) * self.block_size,
                self.virtual_block_topk,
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


def hisparse_decode_paged_cache(
    owner: torch.nn.Module,
    extra_units: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The paged K/V view and block table HiSparse decode attends through."""
    group = owner.index_group
    runtime = group.cache(0).runtime
    kv_cache = owner.impl.kv_view(
        runtime.hot_units.view(-1, owner.indexer.compress_ratio, runtime.row_width)
    )
    block_table = runtime.index_group.shared_topk.physical_topk_indices
    if extra_units > 0:
        block_table = block_table.new_empty(
            block_table.shape[0], block_table.shape[1] + extra_units
        )
    return kv_cache, block_table


def _cap_kv_len(
    metadata: Qwen4ExpQSANvidiaMetadata, block_table: torch.Tensor, page_size: int
) -> Qwen4ExpQSANvidiaMetadata:
    """Bound the FlashInfer plans' KV length by the table they read."""
    kv_len = block_table.shape[1] * page_size
    primts = metadata.nvfp4_primts
    if primts is not None and kv_len < primts.max_seq_len:
        metadata = replace(metadata, nvfp4_primts=replace(primts, max_seq_len=kv_len))
    prefill = metadata.flashinfer_prefill
    if prefill is not None and kv_len < prefill.max_seq_len_kv:
        metadata = replace(
            metadata, flashinfer_prefill=replace(prefill, max_seq_len_kv=kv_len)
        )
    return metadata


def run_hisparse_qsa_attention(
    impl: "Qwen4ExpQSAImpl",
    group: HiSparseMLAIndexGroup,
    layer: torch.nn.Module,
    rows: QSAPagedRows,
    metadata: Qwen4ExpQSAHiSparseMetadata,
    use_prefill_config: bool,
) -> None:
    """Attend through the standard paged contract over HiSparse's caches."""
    cache = group.cache(0)
    runtime = cache.runtime
    num_tokens = rows.query.shape[0]
    num_decode_tokens = metadata.num_decode_tokens
    if cache.all_context_pages_on_device and num_decode_tokens < num_tokens:
        state_indices = runtime.request_state_indices
        assert cache.view is not None and cache.block_table is not None
        assert state_indices is not None
        block_table = cache.block_table[state_indices[: metadata.num_reqs]]
        impl.attend_paged(
            layer,
            rows,
            impl.kv_view(cache.view.cache),
            _cap_kv_len(metadata, block_table, cache.view.block_size),
            use_prefill_config=use_prefill_config,
            block_table=block_table,
        )
        return
    compress_ratio = layer.indexer.compress_ratio
    if num_decode_tokens:
        decode = rows[:num_decode_tokens]
        logical_units = group.logical_topk_indices[:num_decode_tokens]
        assert metadata.seq_lens is not None
        decode_rows = metadata.decode_rows
        if decode_rows.attended_units is None or cache.draft_layer:
            relabel_qsa_decode_rows(
                decode.block_indices,
                decode.positions,
                decode.token_to_req,
                metadata.seq_lens,
                compress_ratio,
                logical_units,
                decode_rows,
            )
            group.set_logical_topk_ready(0)
            assert num_decode_tokens <= runtime.max_swap_rows
            assert cache.host_block_table is not None
            hot_units = cache.resolve_residency(
                metadata.req_id_per_token,
                cache.host_block_table,
                logical_units,
                block_size=metadata.block_size,
                num_valid_rows=metadata.query_start_loc[-1:],
            )
            assert isinstance(hot_units, torch.Tensor)
        else:
            num_decodes = metadata.num_decodes
            attended_units = decode_rows.attended_units[:num_decode_tokens]
            block_topk = decode.block_indices.shape[1]
            extra_units = decode_rows.block_indices.shape[1] - block_topk
            hisparse_group = runtime.index_group
            assert hisparse_group.cached_physical_slots is not None
            assert hisparse_group.cached_visible_units is not None
            assert runtime.request_state_indices is not None
            assert runtime.req_reuse_mask is not None
            assert cache.block_table is not None and cache.view is not None
            in_full_cg = (
                get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            )
            all_reuse = not in_full_cg and runtime.is_decode_all_reuse(num_decodes)
            if all_reuse:
                hisparse_group.decode_reuse_calls += 1
                resolved_units = attended_units
            else:
                relabel_qsa_decode_rows(
                    decode.block_indices,
                    decode.positions,
                    decode.token_to_req,
                    metadata.seq_lens,
                    compress_ratio,
                    logical_units,
                    decode_rows,
                )
                req_ids_for_resolve = metadata.req_id_per_token[:num_decode_tokens]
                if in_full_cg or runtime.has_decode_reuse(num_decodes):
                    decode_query_len = num_decode_tokens // num_decodes
                    row_mask = runtime.decode_row_reuse_mask(
                        num_decodes, decode_query_len
                    )
                    req_ids_for_resolve = torch.where(row_mask, -1, req_ids_for_resolve)
                group.set_logical_topk_ready(0)
                assert num_decode_tokens <= runtime.max_swap_rows
                assert cache.host_block_table is not None
                resolved = cache.resolve_residency(
                    req_ids_for_resolve,
                    cache.host_block_table,
                    logical_units,
                    block_size=metadata.block_size,
                    num_valid_rows=metadata.query_start_loc[-1:],
                )
                assert isinstance(resolved, torch.Tensor)
                resolved_units = resolved
            apply_stridekv_qsa_decode_rows(
                resolved_units=resolved_units,
                positions=decode.positions,
                token_to_req=decode.token_to_req,
                seq_lens=metadata.seq_lens,
                request_state_indices=runtime.request_state_indices,
                req_reuse_mask=runtime.req_reuse_mask,
                cached_physical_slots=hisparse_group.cached_physical_slots,
                cached_visible_units=hisparse_group.cached_visible_units,
                device_block_table=cache.block_table,
                attended_units=attended_units,
                out=decode_rows,
                block_topk=block_topk,
                extra_units=extra_units,
                compress_ratio=compress_ratio,
                dev_units_per_block=cache.view.block_size // compress_ratio,
                attention_block_stride=runtime.residency_hot.attention_block_stride,
                num_reqs=metadata.num_reqs,
                all_reuse=all_reuse,
            )
            hot_units = attended_units
        impl.attend_paged(
            layer,
            QSAPagedRows(
                decode.query,
                decode_rows.block_indices[:num_decode_tokens],
                decode_rows.positions[:num_decode_tokens],
                decode_rows.token_to_req[:num_decode_tokens],
                decode.output,
                decode.output_gate,
            ),
            hisparse_decode_paged_cache(layer)[0],
            replace(
                metadata,
                block_table=hot_units,
                seq_lens=decode_rows.seq_lens[:num_decode_tokens],
                num_decodes=num_decode_tokens,
                num_decode_tokens=num_decode_tokens,
                flashinfer_prefill=None,
                nvfp4_primts=metadata.decode_nvfp4_primts,
            ),
            use_prefill_config=False,
        )
    if num_decode_tokens == num_tokens:
        return
    prefill = metadata.prefill
    assert prefill is not None and metadata.seq_lens is not None
    host_rows = runtime.host_cache.view(-1, metadata.block_size, runtime.row_width)
    staged_cache, block_table, req_ids = group.stage_prefill_rows(
        0, host_rows, metadata
    )
    prefill_rows = rows[num_decode_tokens:]
    impl.attend_paged(
        layer,
        replace(prefill_rows, token_to_req=req_ids),
        impl.kv_view(staged_cache),
        _cap_kv_len(
            replace(
                metadata,
                seq_lens=metadata.seq_lens[metadata.num_decodes :],
                num_decodes=0,
                num_decode_tokens=0,
                nvfp4_primts=prefill.nvfp4_primts,
            ),
            block_table,
            metadata.block_size,
        ),
        use_prefill_config=use_prefill_config,
        block_table=block_table,
    )
