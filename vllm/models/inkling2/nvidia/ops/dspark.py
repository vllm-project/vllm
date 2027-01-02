# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of the Inkling2 DSpark draft, matching the reference implementation."""

import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _mix_rmsnorm_kernel(
    X,
    ALPHA,
    WEIGHT,
    OUT,
    ROW_STRIDE: tl.constexpr,
    TAP_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    TAPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK)
    mixed = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(TAPS):
        x = tl.load(
            X + row * ROW_STRIDE + tap * TAP_STRIDE + h * HIDDEN_STRIDE,
            h < HIDDEN,
            0,
        ).to(tl.float32)
        alpha = tl.load(ALPHA + tap).to(tl.float32)
        mixed += x * alpha
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    weight = tl.load(WEIGHT + h, h < HIDDEN, 0).to(tl.float32)
    tl.store(OUT + row * HIDDEN + h, mixed * inv_rms * weight, h < HIDDEN)


def mix_rmsnorm(
    targets: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm of the `alpha`-weighted sum of `targets[:, i]` (fp32 math).

    `targets` is `(rows, taps, hidden)`; the output has `targets.dtype`.
    """
    rows, taps, hidden = targets.shape
    assert alpha.shape == (taps,) and alpha.is_contiguous()
    assert weight.shape == (hidden,) and weight.is_contiguous()
    out = targets.new_empty((rows, hidden))
    if rows:
        _mix_rmsnorm_kernel[(rows,)](
            targets,
            alpha,
            weight,
            out,
            *targets.stride(),
            taps,
            hidden,
            eps,
            triton.next_power_of_2(hidden),
            num_warps=8,
        )
    return out


@triton.jit
def _qk_norm_rope_kernel(
    X,
    Q_WEIGHT,
    K_WEIGHT,
    COS_SIN,
    POS,
    row_stride,
    q_size,
    NHQ: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    NORM: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    pos = tl.load(POS + t).to(tl.int64)

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    cos = tl.load(COS_SIN + pos * D + half_ar).to(tl.float32)
    sin = tl.load(COS_SIN + pos * D + HALF + half_ar).to(tl.float32)

    is_q = h < NHQ
    col0 = tl.where(is_q, h * D, q_size + (h - NHQ) * D).to(tl.int64)
    row = X + t * row_stride + col0
    if NORM:
        w_ptr = tl.where(is_q, Q_WEIGHT.to(tl.int64), K_WEIGHT.to(tl.int64)).to(
            tl.pointer_type(tl.bfloat16)
        )
        x = tl.load(row + d_ar).to(tl.float32)
        ms = tl.sum(x * x, 0) / D
        inv = 1.0 / tl.sqrt(ms + EPS)
        w1 = tl.load(w_ptr + half_ar).to(tl.float32)
        w2 = tl.load(w_ptr + HALF + half_ar).to(tl.float32)
        x1 = tl.load(row + half_ar).to(tl.float32) * inv * w1
        x2 = tl.load(row + HALF + half_ar).to(tl.float32) * inv * w2
        x1 = x1.to(tl.bfloat16).to(tl.float32)
        x2 = x2.to(tl.bfloat16).to(tl.float32)
    else:
        x1 = tl.load(row + half_ar).to(tl.float32)
        x2 = tl.load(row + HALF + half_ar).to(tl.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    tl.store(row + half_ar, o1.to(tl.bfloat16))
    tl.store(row + HALF + half_ar, o2.to(tl.bfloat16))


def qk_norm_rope_(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    eps: float,
) -> None:
    """In-place per-head Q/K RMSNorm (rounded to bf16) + neox RoPE on the
    leading `num_q_heads + num_k_heads` heads of the fused `qkv`."""
    head_dim = cos_sin_cache.shape[-1]
    if qkv.shape[0]:
        _qk_norm_rope_kernel[(qkv.shape[0], num_q_heads + num_k_heads)](
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            qkv.stride(0),
            num_q_heads * head_dim,
            NHQ=num_q_heads,
            D=head_dim,
            EPS=eps,
            NORM=True,
        )


def rope_(x: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor):
    """In-place neox RoPE on `x` of shape `(T, H, D)` (fp32 math)."""
    num_tokens, num_heads, head_dim = x.shape
    assert x.stride(1) == head_dim and x.stride(2) == 1
    if num_tokens:
        _qk_norm_rope_kernel[(num_tokens, num_heads)](
            x,
            x,
            x,
            cos_sin_cache,
            positions,
            x.stride(0),
            0,
            NHQ=0,
            D=head_dim,
            EPS=0.0,
            NORM=False,
        )


@triton.jit
def _silu_and_mul_kernel(X, Y, stride_x, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    gate = tl.load(X + row * stride_x + cols, mask, other=0).to(tl.float32)
    up = tl.load(X + row * stride_x + N + cols, mask, other=0).to(tl.float32)
    silu = tl.div_rn(gate, 1.0 + tldevice.exp(-gate))
    tl.store(Y + row * N + cols, (silu * up).to(Y.dtype.element_ty), mask)


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """`silu(gate) * up` in fp32 (precise exp/div), rounded once."""
    num_tokens, width = x.shape
    n = width // 2
    out = x.new_empty((num_tokens, n))
    if num_tokens:
        _silu_and_mul_kernel[(num_tokens, triton.cdiv(n, 1024))](
            x, out, x.stride(0), n, 1024, num_warps=4
        )
    return out


@triton.jit
def _add_softcap_kernel(A, B, OUT, stride_a, stride_b, softcap, N, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    a = tl.load(A + row * stride_a + cols, mask, other=0).to(tl.float32)
    b = tl.load(B + row * stride_b + cols, mask, other=0).to(tl.float32)
    x = (a + b).to(tl.bfloat16)
    x = x / softcap
    x = tldevice.tanh(x)
    x = x * softcap
    tl.store(OUT + row * N + cols, x.to(tl.bfloat16), mask)


def add_softcap(a: torch.Tensor, b: torch.Tensor, softcap: float) -> torch.Tensor:
    """bf16 `softcap * tanh(bf16(a + b) / softcap)` of two bf16 2D tensors."""
    rows, n = a.shape
    assert a.stride(1) == 1 and b.stride(1) == 1
    out = a.new_empty((rows, n))
    if rows:
        _add_softcap_kernel[(triton.cdiv(n, 1024), rows)](
            a, b, out, a.stride(0), b.stride(0), softcap, n, 1024
        )
    return out


@triton.jit
def _round_bf16(x):
    # fp32 -> bf16 -> fp32 (round to nearest even) on the bits: the compiler
    # folds an extf(truncf(x)) pair, and with it fuses mul + add into an FMA.
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _markov_gate_kernel(RAW, STATE, OUT, LATENT, RANK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, RANK)
    raw = RAW + row * 3 * RANK + c
    gate = _round_bf16(tl.load(raw))
    cand = _round_bf16(tl.load(raw + RANK))
    out = _round_bf16(tl.load(raw + 2 * RANK))
    state = tl.load(STATE + row * RANK + c).to(tl.float32)
    # Each torch op of the reference rounds to bf16; its sigmoid is
    # 1 / (1 + expf(-x)) with IEEE division.
    gate = _round_bf16(tldevice.div_rn(1.0, 1.0 + tldevice.exp(-gate)))
    cand = _round_bf16(tldevice.tanh(cand))
    keep = _round_bf16(gate * state)
    update = _round_bf16(_round_bf16(1.0 - gate) * cand)
    tl.store(OUT + row * RANK + c, (keep + update).to(tl.bfloat16))
    tl.store(LATENT + row * RANK + c, tldevice.tanh(out).to(tl.bfloat16))


def markov_gate(
    raw: torch.Tensor, state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The recurrent head's gating of the fp32 `rnn_proj` output `raw`
    (rounded to bf16 first), as the reference's bf16 torch ops: returns
    `(gate * state + (1 - gate) * tanh(cand), tanh(out))`."""
    rows, rank = state.shape
    assert raw.shape == (rows, 3 * rank) and raw.is_contiguous()
    assert state.is_contiguous() and rank & (rank - 1) == 0
    out, latent = torch.empty_like(state), torch.empty_like(state)
    if rows:
        _markov_gate_kernel[(rows,)](raw, state, out, latent, rank)
    return out, latent


@triton.jit
def _add_softcap_argmax_partial_kernel(
    A,
    B,
    PV,
    PI,
    stride_a,
    stride_b,
    softcap,
    N,
    valid_limit,
    shard_offset,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    valid = cols < valid_limit
    a = tl.load(A + row * stride_a + cols, mask, other=0).to(tl.float32)
    b = tl.load(B + row * stride_b + cols, mask, other=0).to(tl.float32)
    x = (a + b).to(tl.bfloat16)
    x = x / softcap
    x = tldevice.tanh(x)
    x = x * softcap
    val = x.to(tl.bfloat16).to(tl.float32)
    val = tl.where(valid & (val == val), val, float("-inf"))
    rel_idx = tl.argmax(val, axis=0)
    max_val = tl.max(val, axis=0)
    tl.store(PV + row * SPLITS + part, max_val)
    tl.store(
        PI + row * SPLITS + part,
        (part * BLOCK + rel_idx + shard_offset).to(tl.int32),
    )


@triton.jit
def _fused_markov_argmax_partial_kernel(
    BaseLogits,
    FoldBias,
    FoldWeight,
    Latent,
    PV,
    PI,
    stride_base,
    stride_w,
    stride_lat,
    softcap,
    N,
    valid_limit,
    shard_offset,
    SPLITS: tl.constexpr,
    R: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    part = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    cols = part * BN + tl.arange(0, BN)
    mask = cols < N
    valid = cols < valid_limit

    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in tl.static_range(0, R, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            FoldWeight + cols[:, None].to(tl.int64) * stride_w + ks[None, :],
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        lat = tl.load(Latent + row * stride_lat + ks).to(tl.float32)
        acc += tl.sum(w * lat[None, :], axis=1)

    bias = tl.load(FoldBias + cols, mask=mask, other=0.0).to(tl.float32)
    base = tl.load(BaseLogits + row * stride_base + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    # Match torch.addmm(fold_bias, latent, fold_weight.T) -> bf16, then add_softcap.
    bias_bf16 = (acc + bias).to(tl.bfloat16).to(tl.float32)
    x = (base + bias_bf16).to(tl.bfloat16)
    x = x / softcap
    x = tldevice.tanh(x)
    x = x * softcap
    val = x.to(tl.bfloat16).to(tl.float32)
    val = tl.where(valid & (val == val), val, float("-inf"))

    rel_idx = tl.argmax(val, axis=0)
    max_val = tl.max(val, axis=0)
    tl.store(PV + row * SPLITS + part, max_val)
    tl.store(
        PI + row * SPLITS + part,
        (part * BN + rel_idx + shard_offset).to(tl.int32),
    )


@triton.jit
def _argmax_pack_finish_kernel(
    PV,
    PI,
    OutPacked,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(PV + row * SPLITS + offs, offs < SPLITS, other=float("-inf"))
    best_part = tl.argmax(vals, axis=0)
    best_val = tl.max(vals, axis=0)
    best_idx = tl.load(PI + row * SPLITS + best_part)
    tl.store(OutPacked + row * 2 + 0, best_val.to(tl.int32, bitcast=True))
    tl.store(OutPacked + row * 2 + 1, best_idx)


def add_softcap_local_argmax(
    base_logits: torch.Tensor,
    bias: torch.Tensor,
    softcap: float,
    vocab_size: int,
    shard_offset: int = 0,
) -> torch.Tensor:
    """TP-local `add_softcap` + argmax (NaN as -inf, ties to first index).

    Returns a `[rows, 2]` int32 tensor packing `(max_val_fp32_bits, global_idx)`
    per row without materializing the `[rows, vocab_shard]` logits tensor.
    """
    rows, n = base_logits.shape
    assert base_logits.stride(1) == 1 and bias.stride(1) == 1
    packed = torch.empty((rows, 2), dtype=torch.int32, device=base_logits.device)
    if rows == 0:
        return packed
    valid_limit = max(0, min(n, vocab_size - shard_offset))
    block = 2048
    splits = triton.cdiv(n, block)
    pv = torch.empty((rows, splits), dtype=torch.float32, device=base_logits.device)
    pi = torch.empty((rows, splits), dtype=torch.int32, device=base_logits.device)
    _add_softcap_argmax_partial_kernel[(rows, splits)](
        base_logits,
        bias,
        pv,
        pi,
        base_logits.stride(0),
        bias.stride(0),
        softcap,
        n,
        valid_limit,
        shard_offset,
        SPLITS=splits,
        BLOCK=block,
        num_warps=4,
    )
    _argmax_pack_finish_kernel[(rows,)](
        pv,
        pi,
        packed,
        SPLITS=splits,
        BLOCK=triton.next_power_of_2(splits),
        num_warps=4,
    )
    return packed


def fused_markov_local_argmax(
    base_logits: torch.Tensor,
    fold_bias: torch.Tensor,
    fold_weight: torch.Tensor,
    latent: torch.Tensor,
    softcap: float,
    vocab_size: int,
    shard_offset: int = 0,
) -> torch.Tensor:
    """Fused `base_logits + (fold_bias + latent @ fold_weight.T)` -> softcap ->
    TP-local argmax in one HBM pass over `fold_weight`.

    Returns a `[rows, 2]` int32 tensor packing `(max_val_fp32_bits, global_idx)`.
    """
    rows, n = base_logits.shape
    rank = fold_weight.shape[1]
    assert base_logits.stride(1) == 1 and fold_weight.stride(1) == 1
    assert fold_bias.stride(0) == 1 and latent.stride(1) == 1
    packed = torch.empty((rows, 2), dtype=torch.int32, device=base_logits.device)
    if rows == 0:
        return packed
    valid_limit = max(0, min(n, vocab_size - shard_offset))
    bn = 128
    bk = 64 if rank >= 64 and rank % 64 == 0 else rank
    splits = triton.cdiv(n, bn)
    pv = torch.empty((rows, splits), dtype=torch.float32, device=base_logits.device)
    pi = torch.empty((rows, splits), dtype=torch.int32, device=base_logits.device)
    _fused_markov_argmax_partial_kernel[(splits, rows)](
        base_logits,
        fold_bias,
        fold_weight,
        latent,
        pv,
        pi,
        base_logits.stride(0),
        fold_weight.stride(0),
        latent.stride(0),
        softcap,
        n,
        valid_limit,
        shard_offset,
        SPLITS=splits,
        R=rank,
        BN=bn,
        BK=bk,
        num_warps=4,
    )
    _argmax_pack_finish_kernel[(rows,)](
        pv,
        pi,
        packed,
        SPLITS=splits,
        BLOCK=triton.next_power_of_2(splits),
        num_warps=4,
    )
    return packed


def merge_tp_argmax(gathered_packed: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Reduce `[tp_size * rows, 2]` int32 packed `(max_val_fp32_bits, global_idx)`
    pairs across TP ranks into `[rows]` int64 global argmax indices.

    Ties resolve to the smallest rank (smallest global index), matching full-vocab
    `greedy_argmax`.
    """
    rows = gathered_packed.shape[0] // tp_size
    if rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=gathered_packed.device)
    if tp_size == 1:
        return gathered_packed[:, 1].to(torch.int64)
    packed = gathered_packed.view(tp_size, rows, 2)
    vals = packed[:, :, 0].view(torch.float32)
    idxs = packed[:, :, 1]
    best_rank = vals.argmax(dim=0)
    row_ar = torch.arange(rows, device=idxs.device)
    return idxs[best_rank, row_ar].to(torch.int64)
