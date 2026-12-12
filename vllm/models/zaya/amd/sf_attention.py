# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-forward decode attention on gfx950 (MI350X / MI355X) as one HIP kernel.

Per request, the 8 verify rows (causal) and the 16 canvas rows (the request's
prefix through its first verify row, plus all canvas rows) attend over the
paged prefix and this step's K/V, which the kernel reads from the given rows
rather than from the cache. Work is split over the KV sequence by a Triton
planner that balances 32-key tiles across workgroups; a second kernel folds
the split partials. The canvas output is final (no LSE merge needed).

The HIP sources (sf_attention.hip, sf_attention_api.hip) compile with hipcc at
first use (hip.py).
"""

import ctypes
import functools

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import tl, triton

from . import hip

VERIFY_ROWS = 8
CANVAS_ROWS = 16
QUERY_HEADS = 8
KV_HEADS = 2
HEAD_DIM = 128
# The kernel's page: cache blocks are read as 16-token pages
PAGE_SIZE = 16
# Workspace rows per request (the kernel's 32-row query tile)
WORKSPACE_ROWS = 32
# Split capacity per request in the partials arena
MAX_SPLITS = 64
# Workgroup budget of the plan: BASE_SLOTS up to BASE_SLOTS / 2 requests,
# then LONG_SLOTS (at least two splits per request), as tuned on MI355X. Below
# 4 requests fewer splits win (the combine pass costs more than the extra
# parallelism saves): 32 slots for one request and 64 for two or three.
SMALL_SLOTS = 32
BASE_SLOTS = 128
LONG_SLOTS = 256
MAX_REQUESTS = LONG_SLOTS


@triton.jit
def _plan_kernel(
    prefix_lens,
    plan,
    counts,
    num_requests,
    SMALL: tl.constexpr,
    BASE: tl.constexpr,
    LONG: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
):
    """Splits per request: the smallest per-workgroup tile target whose split
    counts fit the slot budget (binary search), then slot -> (request, split)."""
    request = tl.arange(0, REQUESTS)
    live = request < num_requests
    prefix = tl.maximum(tl.load(prefix_lens + request, live, other=0), 0)
    tiles = tl.where(live, tl.cdiv(prefix + ROWS, 32), 0)
    budget = tl.where(
        num_requests > BASE // 2,
        LONG,
        tl.where(
            num_requests >= 4, BASE, tl.where(num_requests == 1, SMALL, 2 * SMALL)
        ),
    )
    lo = tl.full((), 1, tl.int32)
    hi = tl.maximum(tl.max(tiles, 0), 1)
    for _ in tl.static_range(14):  # tiles <= 4097 at 131072 tokens
        mid = (lo + hi) // 2
        need = tl.sum(tl.where(live, tl.minimum(MAX_SPLITS, tl.cdiv(tiles, mid)), 0), 0)
        fits = need <= budget
        hi = tl.where(fits, mid, hi)
        lo = tl.where(fits, lo, mid + 1)
    split_counts = tl.where(live, tl.minimum(MAX_SPLITS, tl.cdiv(tiles, lo)), 0)
    ends = tl.cumsum(split_counts)
    starts = ends - split_counts
    if tl.program_id(0) == 0:
        tl.store(counts + request, split_counts, live)
    slot = tl.program_id(0) * 32 + tl.arange(0, 32)
    owns = (slot[:, None] >= starts[None, :]) & (slot[:, None] < ends[None, :])
    active = slot < tl.sum(split_counts, 0)
    owner = tl.sum(tl.where(owns, request[None, :], 0), 1)
    first = tl.sum(tl.where(owns, starts[None, :], 0), 1)
    tl.store(plan + slot * 2, tl.where(active, owner, -1))
    tl.store(plan + slot * 2 + 1, tl.where(active, slot - first, -1))


@functools.cache
def _workspace(
    capacity: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split partials (BF16) and their LSEs for `capacity` requests. The arena
    is indexed by request, so one buffer serves every batch size."""
    assert capacity <= MAX_REQUESTS, (
        f"gfx950 single-forward attention plans at most {MAX_REQUESTS} requests"
    )
    row_heads = capacity * WORKSPACE_ROWS * QUERY_HEADS
    return (
        torch.empty(
            2 * MAX_SPLITS * row_heads * HEAD_DIM, dtype=torch.bfloat16, device=device
        ),
        torch.empty(2 * MAX_SPLITS * row_heads, dtype=torch.float32, device=device),
    )


@functools.cache
def _library() -> ctypes.CDLL:
    lib = hip.load_library("sf_attention")
    p, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
    lib.zaya_sf_pages_fit.argtypes = [i64, i64]
    lib.zaya_sf_pages_fit.restype = i32
    lib.zaya_sf_attention_forward.argtypes = (
        [p] * 4
        + [i32] * 3
        + [p] * 6
        + [i32, p, p, p, p, p]
        + [i32] * 9
        + [f32, i32, i32, i32, p, i32, p, p]
    )
    lib.zaya_sf_attention_forward.restype = i32
    return lib


@functools.cache
def _zero_row(device: torch.device) -> torch.Tensor:
    """What the kernel loads for keys past a request's rows."""
    return torch.zeros(HEAD_DIM, dtype=torch.bfloat16, device=device)


@functools.cache
def _plan_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((LONG_SLOTS, 2), dtype=torch.int32, device=device),
        torch.empty(MAX_REQUESTS, dtype=torch.int32, device=device),
    )


def _plan(
    anchors: torch.Tensor,
    block_table: torch.Tensor,
    pages_per_block: int,
    page_factor: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The step's prefix lengths (int32), 16-token page table and work plan,
    computed once per forward and shared by every layer."""
    context = get_forward_context() if is_forward_context_available() else None
    key = (
        anchors.data_ptr(),
        anchors.numel(),
        block_table.data_ptr(),
        pages_per_block,
        page_factor,
    )
    cached = None if context is None else context.additional_kwargs.get("zaya_sf_plan")
    if cached is not None and cached[0] == key:
        return cached[1]
    prefix_lens = anchors.to(torch.int32)
    # Page s of block b starts page_factor * b + s pages into the cache
    page_table = (
        (
            block_table[:, :, None] * page_factor
            + torch.arange(
                pages_per_block, device=block_table.device, dtype=block_table.dtype
            )
        )
        .flatten(1)
        .to(torch.int32)
    )
    plan, counts = _plan_buffers(anchors.device)
    num_requests = anchors.numel()
    _plan_kernel[(LONG_SLOTS // 32,)](
        prefix_lens,
        plan,
        counts,
        num_requests,
        SMALL=SMALL_SLOTS,
        BASE=BASE_SLOTS,
        LONG=LONG_SLOTS,
        MAX_SPLITS=MAX_SPLITS,
        ROWS=VERIFY_ROWS + CANVAS_ROWS,
        REQUESTS=max(32, triton.next_power_of_2(num_requests)),
        num_warps=4,
    )
    result = (prefix_lens, page_table, plan, counts[:num_requests])
    if context is not None:
        context.additional_kwargs["zaya_sf_plan"] = (key, result)
    return result


def supports(
    num_requests: int,
    verify_rows: int,
    canvas_rows: int,
    query: torch.Tensor,
    key_cache: torch.Tensor,
) -> bool:
    """Whether a decode step's shapes are the kernel's: the K7 canvas, 8 x 128
    query heads over 2 KV heads, and a BF16 cache whose blocks split into
    16-token pages at a common page stride."""
    blocks, block_size, kv_heads, head_dim = key_cache.shape
    block_stride, token_stride = key_cache.stride(0), key_cache.stride(1)
    return (
        0 < num_requests <= MAX_REQUESTS
        and verify_rows == VERIFY_ROWS
        and canvas_rows == CANVAS_ROWS
        and query.shape[1:] == (QUERY_HEADS, HEAD_DIM)
        and (kv_heads, head_dim) == (KV_HEADS, HEAD_DIM)
        and key_cache.dtype == torch.bfloat16
        and block_size % PAGE_SIZE == 0
        and block_stride % (PAGE_SIZE * token_stride) == 0
    )


def sf_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    anchors: torch.Tensor,
    scale: float,
    output: torch.Tensor,
    max_requests: int,
) -> None:
    """`output` [R * 24, 8, 128] for `query` [R * 24, 8, 128] (verify rows of
    all requests, then their canvas rows) and this step's `key` / `value`
    [R * 24, 2, 128]; `key_cache` / `value_cache` are [blocks, block, 2, 128]
    views, `anchors` [R] each request's first verify position, i.e. its
    cached tokens before this step; `max_requests` sizes the workspace (the
    engine's max_num_seqs)."""
    verify = anchors.numel() * VERIFY_ROWS
    token_stride = key_cache.stride(1)
    page_stride = PAGE_SIZE * token_stride
    prefix_lens, page_table, plan, counts = _plan(
        anchors,
        block_table,
        key_cache.shape[1] // PAGE_SIZE,
        key_cache.stride(0) // page_stride,
    )
    partial, lse = _workspace(max_requests, query.device)
    lib = _library()
    assert lib.zaya_sf_pages_fit(page_table.shape[1], MAX_SPLITS), (
        f"page staging capacity exceeded for {page_table.shape[1] * 16} tokens"
    )
    q, qm = query[:verify], query[verify:]
    k, km, v, vm = key[:verify], key[verify:], value[:verify], value[verify:]
    assert q.stride(2) == key.stride(2) == value.stride(2) == key_cache.stride(3) == 1
    hip.check(
        lib.zaya_sf_attention_forward(
            hip.ptr(q),
            hip.ptr(qm),
            hip.ptr(key_cache),
            hip.ptr(value_cache),
            page_stride,
            token_stride,
            key_cache.stride(2),
            hip.ptr(k),
            hip.ptr(km),
            hip.ptr(v),
            hip.ptr(vm),
            hip.ptr(_zero_row(query.device)),
            hip.ptr(page_table),
            page_table.shape[1],
            hip.ptr(prefix_lens),
            hip.ptr(partial),
            hip.ptr(lse),
            hip.ptr(output[:verify]),
            hip.ptr(output[verify:]),
            q.stride(0),
            qm.stride(0),
            q.stride(1),
            k.stride(0),
            km.stride(0),
            k.stride(1),
            v.stride(0),
            vm.stride(0),
            v.stride(1),
            scale,
            MAX_SPLITS,
            0,
            anchors.numel(),
            hip.ptr(plan),
            plan.shape[0],
            hip.ptr(counts),
            hip.stream(),
        ),
        "gfx950 single-forward attention",
    )
