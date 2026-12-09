# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 payloads for the Ulysses all-to-all exchanges (`ulysses_sp`).

A payload row carries `cols` values as FP8 E4M3 with one FP32 scale per `head_dim`
values (one per token and head), packed as `[cols FP8 bytes | cols // head_dim FP32
scales]`, so one all-to-all moves both. `quant_pack` also does the layout change in
front of the exchange (rows of each destination rank contiguous) and
`dequant_unpack` the one after it.

The copy-engine exchanges (`ulysses_ce`) add an `EpochWait` to the consumers: the
kernel waits for the peers' epoch flags itself and reads their rows past the
caches. Their MoE reduce-scatter moves INT8 rows with one FP32 scale per `group`
values in the same row layout (`post_expert_finalize_packed`, `sum_groups`).
"""

from typing import NamedTuple

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_HEADS_PER_PROGRAM = 32
_NUM_WARPS = 2
_INT8_MAX = tl.constexpr(127.0)


def row_bytes(cols: int, head_dim: int) -> int:
    """Bytes of one packed row of `cols` values."""
    return cols + cols // head_dim * 4


class EpochWait(NamedTuple):
    """The peers' arrival flags of a copy-engine exchange: `flags` holds one int32
    per (chunk, source rank) at `chunk * world + source`, complete when equal to
    `epoch`; source `own` is this rank and is not waited for. Source rank `r` sent
    the `r`-th of `world` equal blocks of the received rows."""

    flags: torch.Tensor
    epoch: int
    own: int
    world: int


def _wait_args(wait: EpochWait | None, dummy: torch.Tensor) -> tuple:
    if wait is None:
        return dummy, 0, -1, 1
    return wait.flags, wait.epoch, wait.own, wait.world


@triton.jit
def _wait_epoch(flag_ptr, slot, epoch):
    """Spin until flag `slot` equals `epoch`. The loads bypass the caches: a peer's
    copy engine writes the flag, after the data it covers, behind them. The
    caller's data loads follow the loop by control dependency only, and also
    bypass the caches."""
    f = tl.load(flag_ptr + slot, volatile=True, cache_modifier=".cv")
    while f != epoch:
        f = tl.load(flag_ptr + slot, volatile=True, cache_modifier=".cv")


@triton.jit
def _quant_pack_kernel(
    x_ptr,
    x_stride,
    q_ptr,
    s_ptr,
    num_rows,
    rows_per_group,
    cols,
    row_bytes,
    total_heads,
    group_shift,
    out_groups,
    out_row0,
    HEAD: tl.constexpr,
    HPP: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.program_id(1) * HPP + tl.arange(0, HPP)
    hmask = heads < total_heads
    dims = tl.arange(0, HEAD)
    mask = hmask[:, None] & (row < num_rows)
    x = tl.load(
        x_ptr + row.to(tl.int64) * x_stride + heads[:, None] * HEAD + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / FP8_MAX
    q = tl.clamp(x / scale[:, None], -FP8_MAX, FP8_MAX).to(q_ptr.dtype.element_ty)
    heads_per_group = cols // HEAD
    group = (heads // heads_per_group + group_shift) % out_groups
    local = heads % heads_per_group
    base = (group.to(tl.int64) * rows_per_group + out_row0 + row) * row_bytes
    tl.store(
        q_ptr + base[:, None] + local[:, None] * HEAD + dims[None, :],
        q,
        mask=hmask[:, None],
    )
    tl.store(s_ptr + (base + cols) // 4 + local, scale, mask=hmask)


@triton.jit
def _dequant_unpack_kernel(
    q_ptr,
    s_ptr,
    y_ptr,
    y_stride,
    rows_per_group,
    cols,
    row_bytes,
    total_heads,
    flag_ptr,
    epoch,
    own,
    world,
    src_rows,
    chunk_rows,
    HEAD: tl.constexpr,
    HPP: tl.constexpr,
    WAIT: tl.constexpr,
    CACHE: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.program_id(1) * HPP + tl.arange(0, HPP)
    hmask = heads < total_heads
    dims = tl.arange(0, HEAD)
    heads_per_group = cols // HEAD
    group = heads // heads_per_group
    local = heads % heads_per_group
    base = (group.to(tl.int64) * rows_per_group + row) * row_bytes
    if WAIT:
        # Wait for the sources of the packed rows this program reads (each sent
        # `src_rows` consecutive rows, in chunks of `chunk_rows` with a flag each).
        h0 = tl.program_id(1) * HPP
        g1 = (tl.minimum(h0 + HPP, total_heads) - 1) // heads_per_group
        for g in range(h0 // heads_per_group, g1 + 1):
            packed_row = g * rows_per_group + row
            src = packed_row // src_rows
            if src != own:
                chunk = (packed_row % src_rows) // chunk_rows
                _wait_epoch(flag_ptr, chunk * world + src, epoch)
    q = tl.load(
        q_ptr + base[:, None] + local[:, None] * HEAD + dims[None, :],
        mask=hmask[:, None],
        other=0.0,
        cache_modifier=CACHE,
    ).to(tl.float32)
    s = tl.load(
        s_ptr + (base + cols) // 4 + local, mask=hmask, other=0.0, cache_modifier=CACHE
    )
    y = (q * s[:, None]).to(y_ptr.dtype.element_ty)
    tl.store(
        y_ptr + row.to(tl.int64) * y_stride + heads[:, None] * HEAD + dims[None, :],
        y,
        mask=hmask[:, None],
    )


def quant_pack(
    x: torch.Tensor,
    groups: int,
    rows_per_group: int,
    head_dim: int,
    out: torch.Tensor | None = None,
    group_shift: int = 0,
    out_row0: int = 0,
    out_rows: int | None = None,
) -> torch.Tensor:
    """Quantize `x` `[num_rows, groups * cols]` per (row, head) into a packed
    `[groups, rows_per_group, row_bytes]` uint8 buffer: column group `g` of row
    `r` lands at `[g, r]`. Rows past `num_rows` are zero.

    `out`: the contiguous `[out_groups, rows_per_group, row_bytes]` buffer to write
    (`out_groups >= groups`), where group `g` lands at
    `[(g + group_shift) % out_groups]`. `out_row0` / `out_rows`: write only rows
    `[out_row0, out_row0 + out_rows)` of each group, from `x`'s rows
    `[0, out_rows)`."""
    num_rows, width = x.shape
    assert x.stride(-1) == 1 and width % groups == 0
    cols = width // groups
    if out_rows is None:
        out_rows = rows_per_group - out_row0
    assert cols % head_dim == 0 and head_dim % 4 == 0 and num_rows <= out_rows
    assert out_row0 + out_rows <= rows_per_group
    nbytes = row_bytes(cols, head_dim)
    if out is None:
        out = torch.empty(
            (groups, rows_per_group, nbytes), dtype=torch.uint8, device=x.device
        )
    if (
        out.dim() != 3
        or out.shape[0] < groups
        or tuple(out.shape[1:]) != (rows_per_group, nbytes)
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"quant_pack buffer {tuple(out.shape)}, expected "
            f"({groups}+, {rows_per_group}, {nbytes}) contiguous."
        )
    total_heads = width // head_dim
    grid = (out_rows, triton.cdiv(total_heads, _HEADS_PER_PROGRAM))
    fp8 = current_platform.fp8_dtype()
    _quant_pack_kernel[grid](
        x,
        x.stride(0),
        out.view(fp8),
        out.view(torch.float32),
        num_rows,
        rows_per_group,
        cols,
        nbytes,
        total_heads,
        group_shift,
        out.shape[0],
        out_row0,
        HEAD=head_dim,
        HPP=_HEADS_PER_PROGRAM,
        FP8_MAX=torch.finfo(fp8).max,
        num_warps=_NUM_WARPS,
    )
    return out


def dequant_unpack(
    packed: torch.Tensor,
    num_rows: int,
    cols: int,
    head_dim: int,
    dtype: torch.dtype,
    wait: EpochWait | None = None,
    chunk_rows: int = 0,
) -> torch.Tensor:
    """Inverse of `quant_pack`: `[groups, rows_per_group, row_bytes]` ->
    `[num_rows, groups * cols]` of `dtype` (group `g` -> columns `g * cols:`).
    With `wait`, the kernel first waits for the source ranks' flags; with
    `chunk_rows`, each source sent its rows in chunks of `chunk_rows`, each with
    its own flag."""
    groups, rows_per_group, nbytes = packed.shape
    assert nbytes == row_bytes(cols, head_dim) and num_rows <= rows_per_group
    total_heads = groups * cols // head_dim
    y = torch.empty((num_rows, groups * cols), dtype=dtype, device=packed.device)
    if num_rows == 0:
        return y
    src_rows = groups * rows_per_group // (wait.world if wait is not None else 1)
    grid = (num_rows, triton.cdiv(total_heads, _HEADS_PER_PROGRAM))
    _dequant_unpack_kernel[grid](
        packed.view(current_platform.fp8_dtype()),
        packed.view(torch.float32),
        y,
        y.stride(0),
        rows_per_group,
        cols,
        nbytes,
        total_heads,
        *_wait_args(wait, y),
        src_rows,
        chunk_rows or src_rows,
        HEAD=head_dim,
        HPP=_HEADS_PER_PROGRAM,
        WAIT=wait is not None,
        CACHE=".cv" if wait is not None else "",
        num_warps=_NUM_WARPS,
    )
    return y


@triton.jit
def _dequant_norm_gate_quant_kernel(
    q_ptr,
    s_ptr,
    g_ptr,
    g_stride,
    xq_ptr,
    xs_ptr,
    rows_per_group,
    cols,
    row_bytes,
    total_heads,
    eps,
    flag_ptr,
    epoch,
    own,
    groups,
    HEAD: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    WAIT: tl.constexpr,
    CACHE: tl.constexpr,
):
    """One token row: dequantize its packed heads, RMS-normalize each head, gate it
    with sigmoid(g) and quantize the row to FP8 with one scale."""
    row = tl.program_id(0)
    heads = tl.arange(0, BLOCK_HEADS)
    hmask = heads < total_heads
    dims = tl.arange(0, HEAD)
    heads_per_group = cols // HEAD
    group = heads // heads_per_group
    local = heads % heads_per_group
    base = (group.to(tl.int64) * rows_per_group + row) * row_bytes
    if WAIT:
        for g in range(0, groups):
            if g != own:
                _wait_epoch(flag_ptr, g, epoch)
    x = tl.load(
        q_ptr + base[:, None] + local[:, None] * HEAD + dims[None, :],
        mask=hmask[:, None],
        other=0.0,
        cache_modifier=CACHE,
    ).to(tl.float32)
    s = tl.load(
        s_ptr + (base + cols) // 4 + local, mask=hmask, other=0.0, cache_modifier=CACHE
    )
    x = x * s[:, None]
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD + eps)
    offs = heads[:, None] * HEAD + dims[None, :]
    g = tl.load(
        g_ptr + row.to(tl.int64) * g_stride + offs, mask=hmask[:, None], other=0.0
    ).to(tl.float32)
    y = x * rstd[:, None] * tl.sigmoid(g)
    scale = tl.maximum(tl.max(tl.max(tl.abs(y), axis=1), axis=0), 1e-12) / FP8_MAX
    q = tl.clamp(y / scale, -FP8_MAX, FP8_MAX).to(xq_ptr.dtype.element_ty)
    tl.store(
        xq_ptr + row.to(tl.int64) * (total_heads * HEAD) + offs, q, mask=hmask[:, None]
    )
    tl.store(xs_ptr + row, scale)


def supports_dequant_norm_gate_quant(total_heads: int, head_dim: int) -> bool:
    """Whether one program can hold a token's `total_heads` heads."""
    return (
        head_dim & (head_dim - 1) == 0
        and head_dim % 4 == 0
        and triton.next_power_of_2(total_heads) * head_dim <= 16384
    )


def dequant_norm_gate_quant(
    packed: torch.Tensor,
    num_rows: int,
    cols: int,
    head_dim: int,
    gate: torch.Tensor,
    eps: float,
    wait: EpochWait | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`dequant_unpack`, per-head RMSNorm (no weight) gated by sigmoid(`gate`) and
    per-token FP8 quantization in one pass, with no intermediate rounding: the FP8
    rows `[num_rows, groups * cols]` and their `[num_rows, 1]` float32 scales.
    `wait`: as in `dequant_unpack` (one chunk; group `g` came from rank `g`)."""
    groups, rows_per_group, nbytes = packed.shape
    assert nbytes == row_bytes(cols, head_dim) and num_rows <= rows_per_group
    width = groups * cols
    total_heads = width // head_dim
    assert supports_dequant_norm_gate_quant(total_heads, head_dim)
    assert gate.shape == (num_rows, width) and gate.stride(-1) == 1
    assert wait is None or wait.world == groups
    fp8 = current_platform.fp8_dtype()
    xq = torch.empty((num_rows, width), dtype=fp8, device=packed.device)
    xs = torch.empty((num_rows, 1), dtype=torch.float32, device=packed.device)
    if num_rows == 0:
        return xq, xs
    _dequant_norm_gate_quant_kernel[(num_rows,)](
        packed.view(fp8),
        packed.view(torch.float32),
        gate,
        gate.stride(0),
        xq,
        xs,
        rows_per_group,
        cols,
        nbytes,
        total_heads,
        eps,
        *_wait_args(wait, xs)[:3],
        groups,
        HEAD=head_dim,
        BLOCK_HEADS=triton.next_power_of_2(total_heads),
        FP8_MAX=torch.finfo(fp8).max,
        WAIT=wait is not None,
        CACHE=".cv" if wait is not None else "",
        num_warps=8,
    )
    return xq, xs


@triton.jit
def _post_expert_finalize_packed_kernel(
    x_ptr,
    w_ptr,
    tw_ptr,
    expert_ids_ptr,
    expert_map_ptr,
    stride_ids,
    H,
    eps,
    gain_center,
    stride_xt,
    stride_xk,
    stride_twt,
    stride_q,
    q_ptr,
    qs_ptr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
):
    """One token: the fused post-expert finalize over the local routes, written
    as INT8 (rounded half away from zero) in `[BLOCK_H // GROUP, GROUP]` tiles,
    so the per-group scales need no relayout."""
    t = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_H // GROUP)
    offs = groups[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs).to(tl.float32) + gain_center
    acc = tl.zeros([BLOCK_H // GROUP, GROUP], dtype=tl.float32)
    for k in tl.static_range(K):
        expert = tl.load(expert_ids_ptr + t * stride_ids + k)
        local = tl.load(expert_map_ptr + expert, mask=expert >= 0, other=-1) >= 0
        if local:
            x = tl.load(x_ptr + t * stride_xt + k * stride_xk + offs).to(tl.float32)
            if HAS_WEIGHT and WEIGHT_FIRST:
                x = x * w
            scale = tl.rsqrt(tl.sum(tl.sum(x * x, axis=1), axis=0) / H + eps)
            acc += x * (scale * tl.load(tw_ptr + t * stride_twt + k).to(tl.float32))
    if HAS_WEIGHT and not WEIGHT_FIRST:
        acc = acc * w
    qscale = tl.maximum(tl.max(tl.abs(acc), axis=1), 1e-12) / _INT8_MAX
    v = tl.clamp(acc / qscale[:, None], -_INT8_MAX, _INT8_MAX)
    v = tl.where(v >= 0, v + 0.5, v - 0.5)
    tl.store(q_ptr + t * stride_q + offs, v.to(tl.int8))
    tl.store(qs_ptr + (t * stride_q + BLOCK_H) // 4 + groups, qscale)


def post_expert_finalize_packed(
    routed: torch.Tensor,
    weight: torch.Tensor | None,
    topk_weights: torch.Tensor,
    eps: float,
    gain_center: float,
    weight_first: bool,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    out: torch.Tensor,
    group: int,
) -> None:
    """The fused post-expert finalize over the local routes (`expert_map`), with
    token t's row written to the uint8 `out[t]` as INT8 values followed by one
    float32 scale per `group` values (`row_bytes(H, group)` bytes)."""
    T, K, H = routed.shape
    assert topk_ids.stride(1) == 1 and topk_weights.stride(1) == 1
    assert routed.stride(-1) == 1 and topk_weights.shape == (T, K)
    if T == 0:
        return
    assert triton.next_power_of_2(H) == H and H % group == 0
    assert out.dtype == torch.uint8 and out.shape[0] >= T
    assert out.shape[1] == row_bytes(H, group) and out.stride(1) == 1
    _post_expert_finalize_packed_kernel[(T,)](
        routed,
        weight if weight is not None else routed,
        topk_weights,
        topk_ids,
        expert_map,
        topk_ids.stride(0),
        H,
        eps,
        gain_center,
        routed.stride(0),
        routed.stride(1),
        topk_weights.stride(0),
        out.stride(0),
        out.view(torch.int8),
        out.view(torch.float32),
        K=K,
        BLOCK_H=H,
        GROUP=group,
        HAS_WEIGHT=weight is not None,
        WEIGHT_FIRST=weight_first,
        num_warps=4,
    )


@triton.jit
def _sum_groups_kernel(
    recv_ptr,
    recv_s_ptr,
    own_ptr,
    own_s_ptr,
    own,
    out_ptr,
    xs_ptr,
    rows,
    row_bytes,
    row0,
    flag_ptr,
    epoch,
    WORLD: tl.constexpr,
    HIDDEN: tl.constexpr,
    GROUP: tl.constexpr,
    QUANT: tl.constexpr,
    FP8_MAX: tl.constexpr,
    WAIT: tl.constexpr,
):
    """One row of the sum over the `WORLD` received INT8 row groups; group `own`
    is read from this rank's send buffer."""
    row = tl.program_id(0)
    groups = tl.arange(0, HIDDEN // GROUP)
    cols = groups[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    acc = tl.zeros([HIDDEN // GROUP, GROUP], dtype=tl.float32)
    if WAIT:
        for g in tl.static_range(WORLD):
            if g != own:
                _wait_epoch(flag_ptr, g, epoch)
    for g in tl.static_range(WORLD):
        base = (g * rows + row0 + row).to(tl.int64) * row_bytes
        if g == own:
            x = tl.load(own_ptr + base + cols).to(tl.float32)
            x = x * tl.load(own_s_ptr + (base + HIDDEN) // 4 + groups)[:, None]
        else:
            x = tl.load(recv_ptr + base + cols, cache_modifier=".cv").to(tl.float32)
            s = tl.load(
                recv_s_ptr + (base + HIDDEN) // 4 + groups, cache_modifier=".cv"
            )
            x = x * s[:, None]
        acc += x
    out = row.to(tl.int64) * HIDDEN + cols
    if QUANT:
        scale = tl.maximum(tl.max(tl.max(tl.abs(acc), axis=1), axis=0), 1e-12) / FP8_MAX
        q = tl.clamp(acc / scale, -FP8_MAX, FP8_MAX)
        tl.store(out_ptr + out, q.to(out_ptr.dtype.element_ty))
        tl.store(xs_ptr + row, scale)
    else:
        tl.store(out_ptr + out, acc.to(out_ptr.dtype.element_ty))


def sum_groups(
    recv: torch.Tensor,
    own_send: torch.Tensor,
    own: int,
    hidden: int,
    group: int,
    out_dtype: torch.dtype,
    quant: bool,
    wait: EpochWait | None = None,
    row_range: tuple[int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sum the `[W, rows, row_bytes]` INT8 rows (`post_expert_finalize_packed`
    layout) received from every rank, in float32; group `own` is read from
    `own_send` (same layout). Returns the `[rows, hidden]` sum in `out_dtype`, or
    with `quant` its per-token FP8 rows and `[rows, 1]` float32 scales.
    `row_range`: only rows `[r0, r1)` (`wait.flags` then holds that chunk's flags)."""
    world, rows = recv.shape[:2]
    r0, r1 = row_range if row_range is not None else (0, rows)
    assert recv.shape[2] == row_bytes(hidden, group) and own_send.shape == recv.shape
    assert wait is None or (wait.world == world and wait.own == own)
    fp8 = current_platform.fp8_dtype()
    y = torch.empty(
        (r1 - r0, hidden), dtype=fp8 if quant else out_dtype, device=recv.device
    )
    xs = torch.empty((r1 - r0, 1), dtype=torch.float32, device=recv.device)
    if r1 == r0:
        return (y, xs) if quant else y
    _sum_groups_kernel[(r1 - r0,)](
        recv.view(torch.int8),
        recv.view(torch.float32),
        own_send.view(torch.int8),
        own_send.view(torch.float32),
        own,
        y,
        xs,
        rows,
        recv.shape[2],
        r0,
        *_wait_args(wait, xs)[:2],
        WORLD=world,
        HIDDEN=hidden,
        GROUP=group,
        QUANT=quant,
        FP8_MAX=torch.finfo(fp8).max,
        WAIT=wait is not None,
        num_warps=8,
    )
    return (y, xs) if quant else y
