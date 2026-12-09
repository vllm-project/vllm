# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA attention with FlashInfer's PrimTS QToken-KvBlock-Sparse kernel.

It attends a group of G rows of a request as one tile over the union of their
selected blocks, so each K/V block is read once per group rather than per row.
The metadata builder plans once per step; every layer runs the plan with its
own K/V.
"""

from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.platform_utils import num_compute_units

# K/V dtypes are BF16, FP8 (float8_e4m3fn Q and K/V) or NVFP4 (uint8 rows with
# interleaved scales, BF16 Q). NVFP4 runs every row on PrimTS with a suggested
# group size; BF16/FP8 run prefill rows only, with a fixed group.

# Query rows per BF16/FP8 route, the best on Qwen3.8 prefill shapes.
GROUP_SIZE = 8
# Group sizes the NVFP4 suggestion may pick.
_NVFP4_GROUPS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32)


def is_flashinfer_qsa_supported(
    kv_dtype: torch.dtype,
    block_size: int,
    block_topk: int,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
) -> bool:
    """Whether FlashInfer 0.7.4 can plan this geometry on this device."""
    return (
        current_platform.is_device_capability_family(100)
        # An FP8 cache is allocated as uint8 holding e4m3 bytes; Q matches it.
        and kv_dtype in (torch.bfloat16, torch.uint8)
        and has_flashinfer()
        and block_size in (4, 8, 16, 32, 64, 128)
        and head_dim in (64, 128, 192, 256)
        and block_topk <= 512
        # A tile holds GROUP_SIZE rows x the query heads of one KV head.
        and GROUP_SIZE * (num_heads // num_kv_heads) <= 128
    )


def _wide_group_fits(
    group: int, max_seq_len: int, block_size: int, device: torch.device
) -> bool:
    """Whether G9-G32 metadata, which maps the whole block prefix in shared
    memory, fits the device."""
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.metadata import (  # noqa: E501
        wide_metadata_smem_bytes,
    )

    needed = wide_metadata_smem_bytes(group, max_seq_len, block_size)
    max_smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    return 0 <= needed <= max_smem


@lru_cache
def _plan_workspace_size(
    rows: int,
    routes: int,
    group: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    block_size: int,
    kv_dtype: torch.dtype,
    device: torch.device,
    split_kv: bool,
) -> int:
    """One plan's workspace bytes. Only shapes matter, so placeholder tensors
    stand in."""
    from flashinfer.attention.prims_ts import (
        get_q_token_kv_block_sparse_workspace_size,
    )

    q = torch.empty(1, dtype=_q_dtype(kv_dtype), device=device).expand(
        rows, num_heads, head_dim
    )
    row = head_dim // 2 + head_dim // 16 if kv_dtype == torch.uint8 else head_dim
    k = torch.empty(1, dtype=kv_dtype, device=device).expand(
        1, num_kv_heads, page_size, row
    )
    table = torch.empty(1, dtype=torch.int32, device=device).expand(
        1, cdiv(max_seq_len, page_size)
    )
    qo_indptr = torch.empty(routes + 1, dtype=torch.int32, device=device)
    return get_q_token_kv_block_sparse_workspace_size(
        q,
        k,
        table,
        block_topk=block_topk,
        max_seq_len_kv=max_seq_len,
        qo_indptr=qo_indptr,
        group_size=group,
        kv_block_size=block_size,
        split_kv=split_kv,
        out_dtype=torch.bfloat16,
    )


def qsa_primts_workspace_size(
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
    block_size: int,
    kv_dtype: torch.dtype,
    device: torch.device,
) -> int:
    """Worst-case workspace bytes over every plan the builder makes."""
    nvfp4 = kv_dtype == torch.uint8

    def size(rows: int, routes: int, group: int, split_kv: bool) -> int:
        return _plan_workspace_size(
            rows,
            routes,
            group,
            num_heads,
            num_kv_heads,
            head_dim,
            page_size,
            max_seq_len,
            block_topk,
            block_size,
            kv_dtype,
            device,
            split_kv,
        )

    max_group = 128 // (num_heads // num_kv_heads)

    def supported(group: int, limit: int) -> bool:
        return group <= min(max_group, limit) and (
            group <= 8
            or (
                block_size <= 16
                and _wide_group_fits(group, max_seq_len, block_size, device)
            )
        )

    # Prefill: full groups plus at most one shorter route per request. Any
    # dtype falls back to G=1 for padded rows or empty requests.
    tokens = max_num_batched_tokens
    sizes = [
        size(tokens, min(tokens, cdiv(tokens, g) + max_num_seqs), g, False)
        for g in (_NVFP4_GROUPS if nvfp4 else (1, GROUP_SIZE))
        if not nvfp4 or supported(g, tokens)
    ]
    if nvfp4:  # only NVFP4 runs decode on PrimTS
        decode_tokens = min(
            tokens,
            max(max(capture_sizes, default=1), max_num_seqs * max_decode_query_len),
        )
        # Split-KV scratch is non-monotonic in routes while splits_kv > 1
        # (routes <= ~2 * num_sms); past that it grows up to decode_tokens.
        num_sms = num_compute_units(device.index)
        decode_routes = [*range(1, min(decode_tokens, 2 * num_sms) + 1), decode_tokens]
        sizes += [
            size(min(decode_tokens, routes * g), routes, g, True)
            for g in _NVFP4_GROUPS
            if supported(g, min(max_decode_query_len, decode_tokens))
            for routes in decode_routes
        ]
    return cdiv(max(sizes, default=0), 256) * 256


# Both tables start num_decodes rows in, so their alignment varies per step;
# they are only read one element at a time.
@triton.jit(do_not_specialize_on_alignment=["block_table_ptr", "seq_lens_ptr"])
def _zero_partial_tail_kernel(
    kv_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    stride_block,
    stride_head,
    stride_token,
    stride_table,
    PAGE_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    ROW: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    req = tl.program_id(0)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    seq_len = tl.load(seq_lens_ptr + req).to(tl.int64)
    block_end = (seq_len + KV_BLOCK - 1) // KV_BLOCK * KV_BLOCK
    cols = tl.arange(0, ROW_BLOCK)
    for k in tl.static_range(KV_BLOCK - 1):
        pos = seq_len + k
        if pos < block_end:
            page = tl.load(block_table_ptr + req * stride_table + pos // PAGE_SIZE)
            base = page.to(tl.int64) * stride_block + (pos % PAGE_SIZE) * stride_token
            for h in tl.static_range(NUM_KV_HEADS):
                tl.store(
                    kv_cache_ptr + base + h * stride_head + cols,
                    tl.zeros([ROW_BLOCK], dtype=kv_cache_ptr.dtype.element_ty),
                    mask=cols < ROW,
                )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _sigmoid_gate_mul_kernel(
    output_ptr,
    gate_ptr,
    numel,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    output = tl.load(output_ptr + offsets, mask=mask, other=0.0)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        output_ptr + offsets,
        output.to(tl.float32) * tl.sigmoid(gate.to(tl.float32)),
        mask=mask,
    )


@dataclass
class QSAPrimTSMetadata:
    """One step's PrimTS plan, run by every layer with its own K/V."""

    group: int
    wrapper: Any
    # Packed route offsets, owned here (not by FlashInfer's prepared plan).
    qo_indptr: torch.Tensor
    # NVFP4 skip_topk layers attend one query per route (G=1).
    single_query_wrapper: Any = None
    single_query_qo_indptr: torch.Tensor | None = None


@cache
def _constant_qo_indptr(offsets: tuple[int, ...], device: torch.device) -> torch.Tensor:
    # CUDA graphs replay with the offsets they captured, so each capturable
    # layout keeps one immutable tensor for the process; the layouts are few.
    return torch.tensor(offsets, dtype=torch.int32, device=device)


def _q_dtype(kv_dtype: torch.dtype) -> torch.dtype:
    # An FP8 cache takes FP8 Q with unit scale; BF16 and NVFP4 take BF16 Q.
    return torch.float8_e4m3fn if kv_dtype == torch.float8_e4m3fn else torch.bfloat16


def build_qsa_primts_metadata(
    query_offsets: list[int],
    rows: int,
    is_prefill: bool,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    block_size: int,
    kv_dtype: torch.dtype,
    workspace_buffer: torch.Tensor,
    max_capture_rows: int = 0,
    group_size: int | None = None,
) -> QSAPrimTSMetadata:
    """Plan `rows` query rows split into requests at `query_offsets`."""
    from flashinfer.attention.prims_ts import (
        suggest_q_token_kv_block_sparse_group_size,
    )

    device = workspace_buffer.device
    lengths = [b - a for a, b in zip(query_offsets, query_offsets[1:])]
    nvfp4 = kv_dtype == torch.uint8
    group = GROUP_SIZE
    if nvfp4:
        group_args = (
            max(1, len(lengths)),
            max(lengths, default=1) or 1,
            block_topk * block_size + block_size - 1,
            num_heads,
            num_kv_heads,
            num_compute_units(device.index),
        )
        group_kwargs = dict(
            head_dim=head_dim,
            q_dtype=torch.bfloat16,
            split_kv=not is_prefill,
            kv_block_size=block_size,
        )
        group = suggest_q_token_kv_block_sparse_group_size(
            *group_args,
            **group_kwargs,
            nvfp4_kv=True,
            seq_len_kv=max_seq_len,
            packed_query=True,
        )
        if group > 8 and not _wide_group_fits(group, max_seq_len, block_size, device):
            group = suggest_q_token_kv_block_sparse_group_size(
                *group_args, **group_kwargs
            )
    if group_size is not None:  # tests pin the group size
        group = group_size
    # Padded rows and empty requests have no request-aligned query groups.
    if rows != query_offsets[-1] or not lengths or min(lengths) == 0:
        group = 1
    plan_args = dict(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        max_seq_len=max_seq_len,
        block_topk=block_topk,
        block_size=block_size,
        kv_dtype=kv_dtype,
        split_kv=not is_prefill,
        workspace_buffer=workspace_buffer,
    )
    # CUDA graphs capture uniform batches up to the largest capture size (any
    # classification, e.g. drafter batches wider than a decode) and keep reading
    # their offsets, so those layouts get one immutable tensor for the process.
    constant_offsets = len(set(lengths)) == 1 and rows <= max_capture_rows
    wrapper, qo_indptr = _plan(
        query_offsets,
        rows,
        group,
        constant_offsets=constant_offsets,
        **plan_args,
    )
    # NVFP4 also runs skip_topk layers, which attend one query per route.
    single_query_wrapper = single_query_qo_indptr = None
    if nvfp4:
        single_query_wrapper, single_query_qo_indptr = (
            (wrapper, qo_indptr)
            if group == 1
            else _plan(
                query_offsets,
                rows,
                1,
                constant_offsets=constant_offsets,
                **plan_args,
            )
        )
    return QSAPrimTSMetadata(
        group, wrapper, qo_indptr, single_query_wrapper, single_query_qo_indptr
    )


def _plan(
    query_offsets: list[int],
    rows: int,
    group: int,
    *,
    constant_offsets: bool,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    block_size: int,
    kv_dtype: torch.dtype,
    split_kv: bool,
    workspace_buffer: torch.Tensor,
) -> tuple[Any, torch.Tensor]:
    """Plan `rows` packed query rows split at `query_offsets` into routes of up
    to `group` rows of one request; G=1 routes are single rows, padding included.

    `constant_offsets` keeps one offsets tensor per layout for CUDA graphs
    (uniform, within the largest capture size); otherwise each step gets a fresh
    one (never captured).
    """
    from flashinfer.attention.prims_ts import QTokenKvBlockSparsePagedTSWrapper

    device = workspace_buffer.device
    offsets = (
        tuple(range(rows + 1))
        if group == 1
        else (
            *(
                row
                for a, b in zip(query_offsets, query_offsets[1:])
                for row in range(a, b, group)
            ),
            rows,
        )
    )
    routes = len(offsets) - 1
    if constant_offsets:
        qo_indptr = _constant_qo_indptr(offsets, device)
    else:
        # A fresh pinned tensor per step: async scheduling builds the next
        # step while this copy may still be in flight.
        qo_indptr = torch.tensor(offsets, dtype=torch.int32, pin_memory=True).to(
            device, non_blocking=True
        )
    wrapper = QTokenKvBlockSparsePagedTSWrapper()
    # Plans share the buffer: FlashInfer keeps its zero-at-rest state at the end.
    wrapper.plan(
        routes,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        page_size,
        block_topk,
        max_seq_len,
        device=device,
        workspace_buffer=workspace_buffer,
        group_size=group,
        packed_query=True,
        split_kv=split_kv,
        q_dtype=_q_dtype(kv_dtype),
        kv_dtype=kv_dtype,
        out_dtype=torch.bfloat16,
    )
    return wrapper, qo_indptr


def zero_partial_tail(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
) -> None:
    """Zero the unwritten K/V slots of each request's last sparse block.

    FlashInfer loads whole blocks and its causal mask does not clear NaN/Inf
    in V; unwritten tail slots may hold another cache group's bytes.
    """
    _zero_partial_tail_kernel[(seq_lens.numel(),)](
        kv_cache,
        block_table,
        seq_lens,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        block_table.stride(0),
        PAGE_SIZE=kv_cache.shape[2],
        NUM_KV_HEADS=kv_cache.shape[1],
        ROW=kv_cache.shape[-1],
        ROW_BLOCK=next_power_of_2(kv_cache.shape[-1]),
        KV_BLOCK=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )


def run_qsa_primts(
    wrapper: Any,
    qo_indptr: torch.Tensor,
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    block_indices: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    output_gate: torch.Tensor,
    sm_scale: float,
    v_scale: float = 1.0,
) -> None:
    """Write `sigmoid(output_gate) * attention` into `out`.

    `k_cache`/`v_cache` are HND views; `block_indices` holds the indexer's
    selected blocks, -1 padded; `token_to_req` indexes `block_table`.
    """
    wrapper.run(
        query,
        (k_cache, v_cache),
        block_table,
        block_indices,
        token_to_req,
        positions,
        qo_indptr=qo_indptr,
        sm_scale=sm_scale,
        v_scale=v_scale,
        out=out.view_as(query),
        # Layers share one plan and K/V layout; the first run still validates.
        validate=False,
    )
    numel = out.numel()
    _sigmoid_gate_mul_kernel[(triton.cdiv(numel, 2048),)](
        out,
        output_gate,
        numel,
        BLOCK=2048,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
