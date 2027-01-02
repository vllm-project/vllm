# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 KV cache store and FlashInfer PrimTS attention for Qwen4Exp QSA."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import _sigmoid_gate_mul_kernel
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)


@triton.jit
def _store_qat_row(dst, x, HEAD_DIM: tl.constexpr, NATIVE_E4M3: tl.constexpr):
    groups = tl.reshape(x, (HEAD_DIM // 16, 16))
    abs_x = tl.abs(groups)
    amax = tl.max(tl.where(abs_x == abs_x, abs_x, float("inf")), axis=1)
    scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0)
    if NATIVE_E4M3:
        fp8 = scale.to(tl.float8e4nv)
        bits = fp8.to(tl.uint8, bitcast=True)
        s = fp8.to(tl.float32)
    else:
        # No fp8e4nv cvt below SM89: round to E4M3 (RNE) with integer ops.
        a = scale.to(tl.uint32, bitcast=True)
        q = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20  # normal: exponent, 3 mantissa bits
        # Subnormal: adding 2^14 rounds to the 2^-9 step.
        sub = (scale + 16384.0).to(tl.uint32, bitcast=True) - 0x46800000
        is_sub = scale < 2.0**-6
        bits = tl.where(is_sub, sub, q - (120 << 3))
        s = tl.where(
            is_sub,
            sub.to(tl.float32) * (1.0 / 512.0),
            (q << 20).to(tl.float32, bitcast=True),
        )
    scale_bytes = tl.where(amax < float("inf"), bits, 0x7F).to(tl.uint8)
    # Scaled midpoints and alternating comparisons give round-to-nearest-even
    # without division rounding a value to the wrong side of a tie.
    s = s[:, None]
    code = (
        (abs_x > 0.25 * s).to(tl.int32)
        + (abs_x >= 0.75 * s).to(tl.int32)
        + (abs_x > 1.25 * s).to(tl.int32)
        + (abs_x >= 1.75 * s).to(tl.int32)
        + (abs_x > 2.5 * s).to(tl.int32)
        + (abs_x >= 3.5 * s).to(tl.int32)
        + (abs_x > 5.0 * s).to(tl.int32)
    )
    sign = (groups.to(tl.int32, bitcast=True) >> 31) & 1
    lo, hi = tl.split(tl.reshape(code | (sign << 3), (HEAD_DIM // 2, 2)))
    tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
    tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_bytes)


@triton.jit(do_not_specialize=["num_blocks"])
def _store_nvfp4_kernel(
    cache,
    slots,
    rows,
    stride_block,
    stride_token,
    stride_head,
    stride_row,
    stride_row_head,
    stride_row_dim,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NATIVE_E4M3: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // PAGE_SIZE
    if slot < 0 or page >= num_blocks:
        return

    dims = tl.arange(0, HEAD_DIM)
    x = tl.load(
        rows
        + row.to(tl.int64) * stride_row
        + head * stride_row_head
        + dims * stride_row_dim
    ).to(tl.float32)
    dst = (
        cache
        + page * stride_block
        + (slot % PAGE_SIZE) * stride_token
        + head * stride_head
    )
    _store_qat_row(dst, x, HEAD_DIM, NATIVE_E4M3)


def qsa_store_nvfp4_cache(
    cache: torch.Tensor, slot_mapping: torch.Tensor, rows: torch.Tensor
) -> None:
    """Write post-RoPE K or V as packed E2M1 plus one E4M3 scale per 16 values."""
    if not slot_mapping.numel():
        return
    _store_nvfp4_kernel[(slot_mapping.numel(), rows.shape[1])](
        cache,
        slot_mapping,
        rows,
        *cache.stride()[:3],
        *rows.stride(),
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        HEAD_DIM=rows.shape[2],
        NATIVE_E4M3=current_platform.supports_fp8(),
        num_warps=4,
    )


def qsa_nvfp4_flashinfer_writer_supported() -> bool:
    """Whether FlashInfer's CUDA kernel can write the NVFP4 cache here.

    It covers SM80-90, where FlashInfer's default paged kernel reads the cache.
    The SM100 family (PrimTS) and SM11x-12x (Triton split-K) keep the Triton
    writer. Only `nvfp4_4over6` selects FlashInfer's writer.
    """
    cap = current_platform.get_device_capability()
    return cap is not None and cap.major in (8, 9)


def qsa_store_nvfp4_4over6_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    unit_scale: torch.Tensor,
) -> None:
    """Write post-RoPE K and V rows with FlashInfer's CUDA NVFP4 append kernel.

    Fills the same `[data | scale]` rows as `qsa_store_nvfp4_cache` through views
    of the data and E4M3 scale columns. Values are rounded to E2M1. A 16-value
    block takes the `amax / 6` scale, rounded to E4M3 by the hardware convert,
    or the `amax / 4` scale when that has strictly lower squared error (the
    `nvfp4_4over6` choice). The cache layout is unchanged, so the reader is the
    same.

    `unit_scale` is a scalar float32 CUDA tensor holding 1.0, used as both
    global scales: the reader passes 1.0, so the write must too. A tensor keeps
    the write capturable in a CUDA graph. It must not be the layer's
    `_k_scale`/`_v_scale`, which a checkpoint's serialized cache scales can
    overwrite.
    """
    if not slot_mapping.numel():
        return
    from flashinfer.page import nvfp4_quantize_append_paged_kv_cache_with_slot_mapping

    data_dim = key.shape[2] // 2
    nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        key,
        value,
        slot_mapping,
        (key_cache[..., :data_dim], value_cache[..., :data_dim]),
        (
            key_cache[..., data_dim:].view(torch.float8_e4m3fn),
            value_cache[..., data_dim:].view(torch.float8_e4m3fn),
        ),
        unit_scale,
        unit_scale,
        kv_layout="NHD",
        nvfp4_4over6=_nvfp4_4over6_config(),
    )


@lru_cache
def _nvfp4_4over6_config() -> Any:
    from flashinfer import NVFP44Over6Config

    # FlashInfer's paged append supports only the MSE recipe without fast math,
    # matching the `nvfp4_4over6` choice of the strictly lower squared error.
    return NVFP44Over6Config(err_mode="MSE")


@dataclass
class QSAPrimTSMetadata:
    group: int
    routes: int
    offsets: tuple[int, ...]
    query_layout: tuple[int, ...]
    eager_plan_limit: int
    prefill_plan_limit: int
    max_seq_len: int
    device: torch.device
    workspace_buffer: torch.Tensor
    cache_group: tuple[str, ...] = ()
    _qo_indptr: torch.Tensor | None = None

    @property
    def qo_indptr(self) -> torch.Tensor | None:
        if self.offsets and self._qo_indptr is None:
            self._qo_indptr = torch.tensor(
                self.offsets, dtype=torch.int32, pin_memory=True
            ).to(self.device, non_blocking=True)
        return self._qo_indptr


@lru_cache
def qsa_nvfp4_workspace_size(
    rows: int,
    routes: int,
    group: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    device: torch.device,
    split_kv: bool,
) -> int:
    """Size scratch from geometry without allocating full Q or KV tensors."""
    from flashinfer.attention.prims_ts import (
        get_q_token_kv_block_sparse_workspace_size,
    )

    q = torch.empty(1, dtype=torch.bfloat16, device=device)
    q = q.expand(
        (rows, num_heads, head_dim) if group > 1 else (rows, 1, 1, num_heads, head_dim)
    )
    k = torch.empty(1, dtype=torch.uint8, device=device).expand(
        1, num_kv_heads, page_size, head_dim // 2 + head_dim // 16
    )
    table = torch.empty(1, dtype=torch.int32, device=device).expand(
        1, cdiv(max_seq_len, page_size)
    )
    indptr = (
        torch.empty(routes + 1, dtype=torch.int32, device=device) if group > 1 else None
    )
    return get_q_token_kv_block_sparse_workspace_size(
        q,
        k,
        table,
        block_topk=block_topk,
        max_seq_len_kv=max_seq_len,
        qo_indptr=indptr,
        group_size=group,
        kv_block_size=compress_ratio,
        split_kv=split_kv,
    )


def qsa_nvfp4_max_workspace_size(
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_decode_query_len: int,
    capture_sizes: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    device: torch.device,
) -> int:
    """Upper-bound PrimTS workspace size across decode and prefill shapes."""
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (  # noqa: E501
        metadata as primts_metadata,
    )

    def _ws(rows: int, routes: int, group: int, split_kv: bool) -> int:
        return qsa_nvfp4_workspace_size(
            rows,
            routes,
            group,
            num_heads,
            num_kv_heads,
            head_dim,
            page_size,
            max_seq_len,
            block_topk,
            compress_ratio,
            device,
            split_kv,
        )

    max_group = 128 // (num_heads // num_kv_heads)
    max_smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    supported_groups = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32)

    def _group_supported(g: int, limit: int) -> bool:
        if g > min(max_group, limit):
            return False
        if g <= 8:
            return True
        return (
            compress_ratio <= 16
            and 0
            <= primts_metadata.wide_metadata_smem_bytes(g, max_seq_len, compress_ratio)
            <= max_smem
        )

    max_decode_tokens = min(
        max_num_batched_tokens,
        max(max(capture_sizes, default=1), max_num_seqs * max_decode_query_len),
    )
    # Decode split-KV scratch is non-monotonic in routes while splits_kv > 1
    # (routes <= ~2 * num_sms); past that it is monotonic up to max_decode_tokens.
    num_sms = num_compute_units(device.index)
    decode_routes = [
        *range(1, min(max_decode_tokens, 2 * num_sms) + 1),
        max_decode_tokens,
    ]
    sizes = [
        _ws(min(max_decode_tokens, routes * g), routes, g, True)
        for g in supported_groups
        if _group_supported(g, min(max_decode_query_len, max_decode_tokens))
        for routes in decode_routes
    ]
    for g in supported_groups:
        if not _group_supported(g, max_num_batched_tokens):
            continue
        routes = min(
            max_num_batched_tokens, cdiv(max_num_batched_tokens, g) + max_num_seqs
        )
        sizes.append(_ws(max_num_batched_tokens, routes, g, False))
    return cdiv(max(sizes, default=0), 256) * 256


def build_qsa_nvfp4_primts_metadata(
    query_offsets: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    device: torch.device,
    is_prefill: bool,
    eager_plan_limit: int,
    prefill_plan_limit: int,
    *,
    workspace_buffer: torch.Tensor,
    num_tokens: int | None = None,
    cache_group: tuple[str, ...] = (),
) -> QSAPrimTSMetadata:
    from flashinfer.attention.prims_ts import (
        decode as primts_decode,
    )
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (  # noqa: E501
        metadata as primts_metadata,
    )

    rows = query_offsets[-1] if num_tokens is None else num_tokens
    lengths = [b - a for a, b in zip(query_offsets, query_offsets[1:])]
    group_args = (
        max(1, len(lengths)),
        max(lengths, default=1) or 1,
        block_topk * compress_ratio + compress_ratio - 1,
        num_heads,
        num_kv_heads,
        num_compute_units(device.index),
    )
    group = primts_decode.suggest_q_token_kv_block_sparse_group_size(
        *group_args,
        head_dim=head_dim,
        q_dtype=torch.bfloat16,
        split_kv=not is_prefill,
        kv_block_size=compress_ratio,
        nvfp4_kv=True,
        seq_len_kv=max_seq_len,
        packed_query=True,
    )
    if group > 8:
        needed = primts_metadata.wide_metadata_smem_bytes(
            group, max_seq_len, compress_ratio
        )
        max_smem = torch.cuda.get_device_properties(
            device
        ).shared_memory_per_block_optin
        if not 0 <= needed <= max_smem:
            group = primts_decode.suggest_q_token_kv_block_sparse_group_size(
                *group_args,
                head_dim=head_dim,
                q_dtype=torch.bfloat16,
                split_kv=not is_prefill,
                kv_block_size=compress_ratio,
            )
    # Empty requests and padded rows do not have request-aligned query groups.
    if rows != query_offsets[-1] or not lengths or min(lengths) == 0:
        group = 1
    offsets = (
        tuple(
            row
            for a, b in zip(query_offsets, query_offsets[1:])
            for row in range(a, b, group)
        )
        + (rows,)
        if group > 1
        else ()
    )
    routes = len(offsets) - 1 if offsets else rows
    # Only uniform request boundaries can be recovered from rows/query_len.
    query_layout = (
        (lengths[0],)
        if lengths and min(lengths) == max(lengths) and lengths[0] > 0
        else offsets
    )
    return QSAPrimTSMetadata(
        group,
        routes,
        offsets,
        query_layout,
        eager_plan_limit,
        prefill_plan_limit,
        max_seq_len,
        device,
        workspace_buffer,
        cache_group,
    )


@dataclass
class _QSAPrimTSPlan:
    wrapper: Any
    offsets: torch.Tensor | None
    captured: bool = False


# Captured plans retain their offsets in the persistent workspace until shutdown.
_primts_plans: OrderedDict[tuple, _QSAPrimTSPlan] = OrderedDict()
_primts_prefill_plans: OrderedDict[tuple, _QSAPrimTSPlan] = OrderedDict()


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    output_ptr,
    valid_counts_ptr,
    stride_blocks_row,
    stride_output_row,
    stride_counts_row,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query_position = tl.load(query_positions_ptr + row)
    token = qsa_selected_tokens(
        block_indices_ptr + row * stride_blocks_row,
        query_position,
        columns,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    tl.store(
        output_ptr + row * stride_output_row + columns,
        token,
        mask=columns < OUTPUT_WIDTH,
    )
    if valid_counts_ptr is not None and tl.program_id(1) == 0:
        tl.store(
            valid_counts_ptr + row * stride_counts_row,
            qsa_selection_count(query_position, BLOCK_TOPK, COMPRESS_RATIO),
        )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    compress_ratio: int,
    out: torch.Tensor,
    *,
    valid_counts_out: torch.Tensor | None = None,
) -> None:
    """Expand compressed blocks and the open group's causal tail into tokens."""
    block_topk = block_indices.shape[1]
    output_width = qsa_selection_width(block_topk, compress_ratio)
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert block_indices.stride(1) == 1 and out.stride(1) == 1
    assert out.shape == (block_indices.shape[0], output_width)
    if valid_counts_out is not None:
        assert valid_counts_out.shape == (block_indices.shape[0],)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        out,
        valid_counts_out,
        block_indices.stride(0),
        out.stride(0),
        valid_counts_out.stride(0) if valid_counts_out is not None else 0,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )


def qsa_nvfp4_paged_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    is_prefill: bool,
    out: torch.Tensor,
    gate: torch.Tensor,
) -> None:
    """NVFP4 QSA paged attention via FlashInfer's default backend (SM80-90)."""
    from flashinfer.sparse import qsa_sparse_paged_attention

    output_width = qsa_selection_width(block_ids.shape[1], compress_ratio)
    logical_indices = torch.empty(
        (q.shape[0], output_width + 1), dtype=torch.int32, device=q.device
    )
    expand_qsa_block_indices(
        block_ids,
        positions,
        compress_ratio,
        logical_indices[:, :-1],
        valid_counts_out=logical_indices[:, -1],
    )
    data_dim = q.shape[2] // 2
    qsa_sparse_paged_attention(
        q,
        k[..., :data_dim],
        v[..., :data_dim],
        logical_indices,
        table,
        token_to_req,
        is_prefill,
        out,
        1.0,
        1.0,
        output_gate=gate.reshape_as(q).contiguous(),
        k_sf=k[..., data_dim:].view(torch.float8_e4m3fn),
        v_sf=v[..., data_dim:].view(torch.float8_e4m3fn),
        backend="default",
    )


def qsa_nvfp4_primts_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    metadata: QSAPrimTSMetadata,
    compress_ratio: int,
    is_prefill: bool,
    out: torch.Tensor,
    gate: torch.Tensor,
    *,
    force_single_query: bool = False,
) -> None:
    rows, q_heads, dim = q.shape
    _, page, kv_heads, _ = k.shape
    max_seq_len = metadata.max_seq_len
    topk = block_ids.shape[1]
    k_hnd, v_hnd = k.transpose(1, 2), v.transpose(1, 2)
    splits = not is_prefill
    group = 1 if force_single_query else metadata.group
    routes = rows if force_single_query else metadata.routes
    if group == 1:
        q = q.view(rows, 1, 1, q_heads, dim)
    primts_out = out.view_as(q)

    key = (
        metadata.cache_group,
        q.device,
        k.data_ptr(),
        v.data_ptr(),
        table.shape,
        max_seq_len,
        page,
        q_heads,
        kv_heads,
        dim,
        topk,
        compress_ratio,
        splits,
        group,
        routes,
        rows,
        metadata.query_layout if group > 1 else (),
        q.stride(),
        primts_out.stride(),
        block_ids.stride(),
        token_to_req.stride(),
        positions.dtype,
        positions.stride(),
        metadata.workspace_buffer.data_ptr(),
        metadata.workspace_buffer.numel(),
    )
    plans = _primts_prefill_plans if is_prefill else _primts_plans
    plan = plans.get(key)
    if plan is None:
        indptr = None if group == 1 else metadata.qo_indptr
        size = qsa_nvfp4_workspace_size(
            rows,
            routes,
            group,
            q_heads,
            kv_heads,
            dim,
            page,
            max_seq_len,
            topk,
            compress_ratio,
            q.device,
            splits,
        )
        from flashinfer.attention.prims_ts import (
            QTokenKvBlockSparsePagedTSWrapper,
        )

        buf = metadata.workspace_buffer
        if size > buf.numel():
            raise RuntimeError(
                f"PrimTS workspace ({buf.numel()} B) smaller than required ({size} B)"
            )
        if size % 256 != 0:
            raise RuntimeError(f"PrimTS workspace size ({size} B) is not 256-aligned")
        # Suffix-slice so FlashInfer's tail-anchored zero-at-rest state lands at
        # the same bytes across plans. The sparse route only uses separate-kernel
        # split-KV (never fused counters), so no private buffer is needed.
        workspace_buffer = buf[buf.numel() - size :]
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            routes,
            q_heads,
            kv_heads,
            dim,
            compress_ratio,
            page,
            topk,
            max_seq_len,
            device=q.device,
            workspace_buffer=workspace_buffer,
            group_size=group,
            packed_query=indptr is not None,
            split_kv=splits,
            q_dtype=q.dtype,
            kv_dtype=k.dtype,
            out_dtype=out.dtype,
        )
        plan = _QSAPrimTSPlan(wrapper, indptr)
        plans[key] = plan
        eager_keys = [
            key
            for key, plan in plans.items()
            if key[0] == metadata.cache_group and not plan.captured
        ]
        limit = metadata.prefill_plan_limit if is_prefill else metadata.eager_plan_limit
        if len(eager_keys) > limit:
            del plans[eager_keys[0]]
    else:
        plans.move_to_end(key)

    plan.wrapper.run(
        q,
        (k_hnd, v_hnd),
        table,
        block_ids,
        token_to_req,
        positions,
        qo_indptr=plan.offsets,
        sm_scale=dim**-0.5,
        v_scale=1.0,
        out=primts_out,
    )
    if torch.cuda.is_current_stream_capturing():
        plan.captured = True
    _sigmoid_gate_mul_kernel[(cdiv(out.numel(), 2048),)](
        out,
        gate,
        out.numel(),
        BLOCK=2048,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
    logger.info_once("Qwen4Exp QSA is using PrimTS with inline QAT NVFP4 KV.")


__all__ = [
    "QSAPrimTSMetadata",
    "build_qsa_nvfp4_primts_metadata",
    "qsa_nvfp4_max_workspace_size",
    "qsa_nvfp4_paged_attention",
    "qsa_nvfp4_primts_attention",
    "qsa_nvfp4_flashinfer_writer_supported",
    "qsa_nvfp4_workspace_size",
    "qsa_store_nvfp4_cache",
    "qsa_store_nvfp4_4over6_cache",
]
