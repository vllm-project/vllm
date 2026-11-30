# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 MoE kernels for Intel XPU (Triton).

Provides:
- `select_experts`: exact Inkling2 sigmoid-bias top-k routing with
  log-sigmoid renormalized routing weights.
- `grouped_gemm_nvfp4`: W4A16 on-the-fly dequantized NVFP4 (E2M1 x E4M3 gs=16,
  per-expert outer scale) grouped GEMM over expert-sorted rows.
- `grouped_gemm_mxfp8`: W8A16 on-the-fly dequantized MXFP8 (E4M3 x UE8M0 gs=32)
  grouped GEMM over expert-sorted rows.
- `swiglu`: interleaved (gate, up) softcapped SwiGLU with routing weights.
- `combine`: fp32 top-k combine rounded once to out_dtype.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _sum8(x):
    low, high = tl.split(tl.permute(tl.reshape(x, (x.shape[0], 2, 2, 2)), (0, 1, 3, 2)))
    low, high = tl.split(low + high)
    low, high = tl.split(low + high)
    return low + high


@triton.jit
def _selection_keys(logits, bias, experts, E: tl.constexpr):
    sigmoid = tl.div_rn(1.0, 1.0 + tldevice.exp(-logits))
    selection = sigmoid + bias
    bits = selection.to(tl.uint32, bitcast=True)
    bits = bits ^ tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    keys = (bits.to(tl.uint64) << 16) | (E - experts).to(tl.uint64)
    return tl.where(experts < E, keys, 0)


@triton.jit
def _log_sigmoid(logits):
    return tl.minimum(logits, 0.0) - tldevice.log1p(tldevice.exp(-tl.abs(logits)))


@triton.jit
def _routing_weights(log_probs, route_scale, TOPK: tl.constexpr):
    max_log_probs = tl.max(log_probs, 1)
    shifted = tldevice.exp(log_probs - max_log_probs[:, None])
    total = _sum8(shifted) if TOPK == 8 else tl.sum(shifted, 1)
    logsumexp = max_log_probs + tldevice.log(total)
    return tldevice.exp(log_probs - logsumexp[:, None]) * route_scale


@triton.jit
def _select_experts_kernel(
    Logits,
    Bias,
    ExpertBounds,
    IsPadding,
    Ids,
    Weights,
    route_scale,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    TOPK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E_POW2)[None, :]
    mask = offs < E
    logits = tl.load(Logits + token * E + offs, mask, other=0.0).to(tl.float32)
    bias = tl.load(Bias + offs, mask, other=0.0).to(tl.float32)
    keys = _selection_keys(logits, bias, offs, E)

    slots = tl.arange(0, TOPK)[None, :]
    ids = tl.zeros((1, TOPK), tl.int32)
    selected = tl.zeros((1, TOPK), tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.max(keys, 1)[:, None]
        best_id = E - (best & 0xFFFF).to(tl.int32)
        ids = tl.where(slots == k, best_id, ids)
        hit = keys == best
        best_logit = tl.max(tl.where(hit, logits, float("-inf")), 1)[:, None]
        selected = tl.where(slots == k, best_logit, selected)
        keys = tl.where(hit, 0, keys)

    weights = _routing_weights(_log_sigmoid(selected), route_scale, TOPK)
    lo = tl.load(ExpertBounds)
    hi = tl.load(ExpertBounds + 1)
    local = tl.where((ids >= lo) & (ids < hi), ids - lo, -1)
    if IsPadding is not None:
        is_pad = tl.load(IsPadding + token)
        local = tl.where(is_pad, -1, local)

    out_offs = token * TOPK + slots
    tl.store(Ids + out_offs, local)
    tl.store(Weights + out_offs, weights)


def select_experts(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    expert_bounds: torch.Tensor,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local expert ids `[T, topk]` (-1 if not local/padding) and
    fp32 routing weights `[T * topk]`."""
    tokens = x.shape[0]
    experts = gate_weight.shape[0]
    ids = torch.empty((tokens, topk), dtype=torch.int32, device=x.device)
    weights = torch.empty(tokens * topk, dtype=torch.float32, device=x.device)
    if tokens == 0:
        return ids, weights
    logits = torch.mm(x, gate_weight.t(), out_dtype=torch.float32)
    _select_experts_kernel[(tokens,)](
        logits,
        bias,
        expert_bounds,
        is_padding,
        ids,
        weights,
        route_scale,
        E=experts,
        E_POW2=triton.next_power_of_2(experts),
        TOPK=topk,
        num_warps=4,
    )
    return ids, weights


def sort_tokens_by_expert(
    ids: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort `[T, topk]` local expert ids into contiguous per-expert ranges.

    Returns `(perm, offsets, src2dst, sorted_gammas)` without host syncs:
    - `perm`: `[T * topk]` int32, sorted row `r` comes from flat slot `perm[r]`.
    - `offsets`: `[num_experts + 1]` int32, expert `e` owns `[offsets[e], offsets[e+1])`.
    - `src2dst`: `[T * topk]` int32, flat slot `s` maps to sorted row `src2dst[s]` (-1 if invalid).
    - `sorted_gammas`: `[T * topk]` fp32, routing weight of each sorted row.
    """
    flat_ids = ids.reshape(-1)
    n = flat_ids.numel()
    device = ids.device
    safe_ids = torch.where(
        (flat_ids >= 0) & (flat_ids < num_experts), flat_ids, num_experts
    )
    perm = torch.argsort(safe_ids, stable=True).to(torch.int32)
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=device)
    counts.scatter_add_(
        0, safe_ids.to(torch.int64), torch.ones_like(safe_ids, dtype=torch.int32)
    )
    counts = counts[:num_experts]
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.cumsum(counts, 0, dtype=torch.int32)
    rows = torch.arange(n, dtype=torch.int32, device=device)
    valid_row = rows < offsets[num_experts]
    src2dst = torch.full((n,), -1, dtype=torch.int32, device=device)
    src2dst.scatter_(0, perm.to(torch.int64), torch.where(valid_row, rows, -1))
    sorted_gammas = weights[perm.to(torch.int64)]
    return perm, offsets, src2dst, sorted_gammas


@triton.jit
def _e2m1_to_f32(code):
    exp = (code >> 1) & 3
    mant = (code & 1).to(tl.float32)
    mag = tl.where(
        exp == 0,
        mant * 0.5,
        tl.where(
            exp == 1,
            1.0 + mant * 0.5,
            tl.where(exp == 2, 2.0 + mant, 4.0 + 2.0 * mant),
        ),
    )
    return tl.where((code & 8) != 0, -mag, mag)


@triton.jit
def _grouped_gemm_nvfp4_kernel(
    X,
    W,
    WScale,
    WOuterScale,
    Y,
    Perm,
    Offsets,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(1)
    experts = tl.arange(0, EXPERTS_POW2)
    starts = tl.load(Offsets + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.load(Offsets + experts + 1, experts < NUM_EXPERTS, other=0)
    blocks = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    expert = tl.sum((blocks <= pid).to(tl.int32), 0)
    if expert >= NUM_EXPERTS:
        return
    block = pid - tl.max(tl.where(blocks <= pid, blocks, 0), 0)
    row_start = tl.load(Offsets + expert)
    row_end = tl.load(Offsets + expert + 1)
    rows = (row_start + block * BM).to(tl.int64) + tl.arange(0, BM)
    row_mask = rows < row_end
    x_rows = tl.load(Perm + rows, row_mask, other=0).to(tl.int64) // TOPK if GATHER else rows
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    col_mask = cols < N

    expert_i64 = expert.to(tl.int64)
    w_base = W + (expert_i64 * N + cols[:, None].to(tl.int64)) * (K // 2)
    ws_base = WScale + (expert_i64 * N + cols[:, None].to(tl.int64)) * (K // 16)
    x_base = X + x_rows[:, None] * K

    ks = tl.arange(0, BK)
    kp = tl.arange(0, BK // 2)
    kg = tl.arange(0, BK // 16)

    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(
            x_base + (k0 + ks)[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        packed = tl.load(
            w_base + (k0 // 2 + kp)[None, :],
            mask=col_mask[:, None],
            other=0,
        )
        ws = tl.load(
            ws_base + (k0 // 16 + kg)[None, :],
            mask=col_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        ws_exp = tl.reshape(
            tl.broadcast_to(ws[:, :, None], (BN, BK // 16, 8)),
            (BN, BK // 2),
        )
        lo = (_e2m1_to_f32(packed & 0xF) * ws_exp).to(tl.bfloat16)
        hi = (_e2m1_to_f32((packed >> 4) & 0xF) * ws_exp).to(tl.bfloat16)
        w_bf16 = tl.reshape(tl.join(lo, hi), (BN, BK))
        acc = tl.dot(x, tl.trans(w_bf16), acc)

    outer = tl.load(WOuterScale + expert_i64)
    acc = acc * outer
    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc.to(Y.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


def grouped_gemm_nvfp4(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_outer_scale: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    topk: int,
    gather: bool,
) -> torch.Tensor:
    num_experts, n, k_half = w_packed.shape
    k = k_half * 2
    assert k % 64 == 0
    out = x.new_empty((num_rows, n))
    if num_rows == 0:
        return out
    block_m = 16 if num_rows <= 64 else 64
    block_n = 64
    block_k = 32
    max_blocks = triton.cdiv(num_rows, block_m) + min(num_experts, num_rows) - 1
    _grouped_gemm_nvfp4_kernel[(triton.cdiv(n, block_n), max_blocks)](
        x,
        w_packed,
        w_scale,
        w_outer_scale,
        out,
        perm,
        offsets,
        N=n,
        K=k,
        NUM_EXPERTS=num_experts,
        EXPERTS_POW2=triton.next_power_of_2(num_experts),
        TOPK=topk,
        GATHER=gather,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _grouped_gemm_mxfp8_kernel(
    X,
    W,
    WScale,
    Y,
    Perm,
    Offsets,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(1)
    experts = tl.arange(0, EXPERTS_POW2)
    starts = tl.load(Offsets + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.load(Offsets + experts + 1, experts < NUM_EXPERTS, other=0)
    blocks = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    expert = tl.sum((blocks <= pid).to(tl.int32), 0)
    if expert >= NUM_EXPERTS:
        return
    block = pid - tl.max(tl.where(blocks <= pid, blocks, 0), 0)
    row_start = tl.load(Offsets + expert)
    row_end = tl.load(Offsets + expert + 1)
    rows = (row_start + block * BM).to(tl.int64) + tl.arange(0, BM)
    row_mask = rows < row_end
    x_rows = tl.load(Perm + rows, row_mask, other=0).to(tl.int64) // TOPK if GATHER else rows
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    col_mask = cols < N

    expert_i64 = expert.to(tl.int64)
    w_base = W + (expert_i64 * N + cols[:, None].to(tl.int64)) * K
    ws_base = WScale + (expert_i64 * N + cols[:, None].to(tl.int64)) * (K // 32)
    x_base = X + x_rows[:, None] * K

    ks = tl.arange(0, BK)
    kg = tl.arange(0, BK // 32)

    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(
            x_base + (k0 + ks)[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        wf8 = tl.load(
            w_base + (k0 + ks)[None, :],
            mask=col_mask[:, None],
            other=0.0,
        )
        exp_u8 = tl.load(
            ws_base + (k0 // 32 + kg)[None, :],
            mask=col_mask[:, None],
            other=0,
        ).to(tl.uint32)
        scales_f32 = tl.where(exp_u8 == 0, 0x00400000, exp_u8 << 23).to(
            tl.float32, bitcast=True
        )
        scales_exp = tl.reshape(
            tl.broadcast_to(scales_f32[:, :, None], (BN, BK // 32, 32)),
            (BN, BK),
        )
        w_bf16 = (wf8.to(tl.float32) * scales_exp).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w_bf16), acc)

    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc.to(Y.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


def grouped_gemm_mxfp8(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    topk: int,
    gather: bool,
) -> torch.Tensor:
    num_experts, n, k = w_fp8.shape
    assert k % 64 == 0
    out = x.new_empty((num_rows, n))
    if num_rows == 0:
        return out
    block_m = 16 if num_rows <= 64 else 64
    block_n = 64
    block_k = 32
    max_blocks = triton.cdiv(num_rows, block_m) + min(num_experts, num_rows) - 1
    _grouped_gemm_mxfp8_kernel[(triton.cdiv(n, block_n), max_blocks)](
        x,
        w_fp8,
        w_scale,
        out,
        perm,
        offsets,
        N=n,
        K=k,
        NUM_EXPERTS=num_experts,
        EXPERTS_POW2=triton.next_power_of_2(num_experts),
        TOPK=topk,
        GATHER=gather,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _swiglu_kernel(
    GateUp,
    Gammas,
    Out,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    gamma = tl.load(Gammas + row)
    pairs = tl.load(
        GateUp.to(tl.pointer_type(tl.uint32)) + row * N + cols,
        mask=mask,
        other=0,
    )
    gate = (pairs << 16).to(tl.float32, bitcast=True)
    up = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
    sigmoid = 1.0 / (1.0 + tl.exp2(-gate * 1.4426950408889634))
    if GATE_CAP > 0:
        gate = GATE_CAP * tldevice.tanh(tl.div_rn(gate, GATE_CAP))
    if UP_CAP > 0:
        up = UP_CAP * tldevice.tanh(tl.div_rn(up, UP_CAP))
    y = ((gate * sigmoid) * up) * gamma
    tl.store(Out + row * N + cols, y.to(Out.dtype.element_ty), mask=mask)


def swiglu(
    gate_up: torch.Tensor,
    gammas: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Interleaved (gate, up) softcapped SwiGLU * routing weight `gammas`."""
    rows, width = gate_up.shape
    n = width // 2
    out = gate_up.new_empty((rows, n))
    if rows == 0:
        return out
    block = 256
    _swiglu_kernel[(rows, triton.cdiv(n, block))](
        gate_up,
        gammas,
        out,
        N=n,
        BLOCK=block,
        GATE_CAP=gate_cap,
        UP_CAP=up_cap,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _combine_kernel(
    Down,
    Src2Dst,
    Out,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    acc = tl.zeros((BLOCK,), tl.float32)
    for slot in tl.static_range(TOPK):
        row = tl.load(Src2Dst + token * TOPK + slot).to(tl.int64)
        acc += tl.load(Down + row * H + cols, (row >= 0) & mask, other=0.0).to(
            tl.float32
        )
    tl.store(Out + token * H + cols, acc.to(Out.dtype.element_ty), mask=mask)


def combine(
    down: torch.Tensor,
    src2dst: torch.Tensor,
    topk: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    tokens = src2dst.numel() // topk
    hidden = down.shape[1]
    out = torch.empty((tokens, hidden), dtype=out_dtype, device=down.device)
    if tokens == 0:
        return out
    block = 256
    _combine_kernel[(tokens, triton.cdiv(hidden, block))](
        down,
        src2dst,
        out,
        H=hidden,
        TOPK=topk,
        BLOCK=block,
        num_warps=4,
    )
    return out
