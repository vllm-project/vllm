# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block attention residual: softmax-weighted mix of residual stream blocks.

For each token, sources `x_n` (stored blocks, then the partial block plus an
optional addend, all in fp32) are scored as `(q . x_n) * rsqrt(mean(x_n^2) +
eps)` per pseudo-query `q`; the output is `sum_n softmax_n * x_n`, with
`x_n` RMS-normalized when `normalize_values` is set. The fp32 mix then
goes through the following sublayer's RMSNorm in the same kernel, or is
returned as is (fp32) without a norm weight.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _load_source(
    Stack, stride_s, Last, Addend, row_off, offs, mask, n, N_STACK, HAS_ADDEND
):
    if n < N_STACK:
        x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0)
        x = x.to(tl.float32)
    else:
        x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
        if HAS_ADDEND:
            x = x + tl.load(Addend + row_off + offs, mask, other=0).to(tl.float32)
    return x


@triton.jit
def _mix(
    Stack,
    stride_s,
    Last,
    Addend,
    row_off,
    offs,
    mask,
    probs,
    n_idx,
    N_STACK,
    HAS_ADDEND,
    BLOCK_D,
):
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        x = _load_source(
            Stack, stride_s, Last, Addend, row_off, offs, mask, n, N_STACK, HAS_ADDEND
        )
        acc = tl.fma(tl.sum(tl.where(n_idx == n, probs, 0.0)), x, acc)
    return acc


@triton.jit
def _attn_res_kernel(
    Stack,
    Last,
    Addend,
    Queries,
    NormW,
    Out,
    stride_s,
    T,
    eps,
    norm_eps,
    D: tl.constexpr,
    N_STACK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # One program per (token, query).
    t = tl.program_id(1).to(tl.int64)
    q_off = tl.program_id(0) * D
    row_off = t * D
    n_idx = tl.arange(0, BLOCK_N)
    d_idx = tl.arange(0, BLOCK_D)

    # Pass 1: per-source inverse RMS and query dot products.
    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        sum_sq = tl.zeros((BLOCK_D,), tl.float32)
        dots = tl.zeros((BLOCK_D,), tl.float32)
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            mask = offs < D
            x = _load_source(
                Stack,
                stride_s,
                Last,
                Addend,
                row_off,
                offs,
                mask,
                n,
                N_STACK,
                HAS_ADDEND,
            )
            q = tl.load(Queries + q_off + offs, mask, other=0)
            sum_sq = tl.fma(x, x, sum_sq)
            dots = tl.fma(q, x, dots)
        rstd = tl.rsqrt(tl.fma(tl.sum(sum_sq), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        logits = tl.where(n_idx == n, tl.sum(dots) * rstd, logits)

    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms

    # Pass 2: RMS of the probability-weighted sum; pass 3: normalized sum.
    out_rstd = 1.0
    if APPLY_NORM:
        sum_sq = 0.0
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            acc = (
                _mix(
                    Stack,
                    stride_s,
                    Last,
                    Addend,
                    row_off,
                    offs,
                    offs < D,
                    probs,
                    n_idx,
                    N_STACK,
                    HAS_ADDEND,
                    BLOCK_D,
                )
                * inv_sum
            )
            sum_sq += tl.sum(acc * acc)
        out_rstd = tl.rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
    out = Out + tl.program_id(0).to(tl.int64) * T * D + row_off
    for d0 in tl.range(0, D, BLOCK_D):
        offs = d0 + d_idx
        mask = offs < D
        acc = (
            _mix(
                Stack,
                stride_s,
                Last,
                Addend,
                row_off,
                offs,
                mask,
                probs,
                n_idx,
                N_STACK,
                HAS_ADDEND,
                BLOCK_D,
            )
            * inv_sum
        )
        if APPLY_NORM:
            w = tl.load(NormW + q_off + offs, mask, other=0).to(tl.float32)
            acc = acc * out_rstd * w
        tl.store(out + offs, acc.to(Out.dtype.element_ty), mask)


@triton.jit
def _row_logits(qa, qb, xa, xb, rstd, logits, n_idx, n):
    dot = tl.sum(qa * xa) + tl.sum(qb * xb)
    return tl.where(n_idx == n, dot * rstd, logits)


@triton.jit
def _row_probs(logits, inv_rms, NORMALIZE: tl.constexpr):
    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms
    return probs, inv_sum


@triton.jit
def _row_store(acc_a, acc_b, inv_sum, NormW, Out, q, T, row_off, da, db, mask_a, mask_b,
               norm_eps, D: tl.constexpr, APPLY_NORM: tl.constexpr):  # fmt: skip
    acc_a = acc_a * inv_sum
    acc_b = acc_b * inv_sum
    out = Out + q.to(tl.int64) * T * D + row_off
    if APPLY_NORM:
        sum_sq = tl.sum(acc_a * acc_a) + tl.sum(acc_b * acc_b)
        out_rstd = tl.rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        wa = tl.load(NormW + q * D + da, mask_a, other=0).to(tl.float32)
        wb = tl.load(NormW + q * D + db, mask_b, other=0).to(tl.float32)
        acc_a = acc_a * out_rstd * wa
        acc_b = acc_b * out_rstd * wb
    tl.store(out + da, acc_a.to(Out.dtype.element_ty), mask_a)
    tl.store(out + db, acc_b.to(Out.dtype.element_ty), mask_b)


@triton.jit
def _attn_res_row_kernel(
    Stack,
    Last,
    Addend,
    Queries,
    NormW,
    Out,
    stride_s,
    T,
    eps,
    norm_eps,
    D: tl.constexpr,
    N_STACK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NUM_Q: tl.constexpr = 1,
):
    # One program per (token, NUM_Q queries from program_id(0) * NUM_Q) holds
    # the row in registers as a power-of-2 head [0, BLOCK_A) and a masked tail
    # [BLOCK_A, D), so the sources are read twice instead of three times, and
    # once for all of the program's queries. Each query runs the same
    # arithmetic as with NUM_Q = 1 (up to 3 queries).
    tl.static_assert(NUM_Q <= 3)
    t = tl.program_id(1).to(tl.int64)
    q0 = tl.program_id(0) * NUM_Q
    row_off = t * D
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = da < D
    mask_b = db < D
    n_idx = tl.arange(0, BLOCK_N)
    src = (Stack, stride_s, Last, Addend, row_off)
    q0a = tl.load(Queries + q0 * D + da, mask_a, other=0)
    q0b = tl.load(Queries + q0 * D + db, mask_b, other=0)
    q1a, q1b, q2a, q2b = q0a, q0b, q0a, q0b
    if NUM_Q > 1:
        q1a = tl.load(Queries + (q0 + 1) * D + da, mask_a, other=0)
        q1b = tl.load(Queries + (q0 + 1) * D + db, mask_b, other=0)
    if NUM_Q > 2:
        q2a = tl.load(Queries + (q0 + 2) * D + da, mask_a, other=0)
        q2b = tl.load(Queries + (q0 + 2) * D + db, mask_b, other=0)

    logits0 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    logits1 = logits0
    logits2 = logits0
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)
        rstd = tl.rsqrt(tl.fma(tl.sum(xa * xa) + tl.sum(xb * xb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        logits0 = _row_logits(q0a, q0b, xa, xb, rstd, logits0, n_idx, n)
        if NUM_Q > 1:
            logits1 = _row_logits(q1a, q1b, xa, xb, rstd, logits1, n_idx, n)
        if NUM_Q > 2:
            logits2 = _row_logits(q2a, q2b, xa, xb, rstd, logits2, n_idx, n)

    probs0, inv_sum0 = _row_probs(logits0, inv_rms, NORMALIZE)
    probs1, inv_sum1 = probs0, inv_sum0
    probs2, inv_sum2 = probs0, inv_sum0
    if NUM_Q > 1:
        probs1, inv_sum1 = _row_probs(logits1, inv_rms, NORMALIZE)
    if NUM_Q > 2:
        probs2, inv_sum2 = _row_probs(logits2, inv_rms, NORMALIZE)

    acc0a = tl.zeros((BLOCK_A,), tl.float32)
    acc0b = tl.zeros((BLOCK_B,), tl.float32)
    acc1a, acc1b, acc2a, acc2b = acc0a, acc0b, acc0a, acc0b
    for n in tl.static_range(N_STACK + 1):
        xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)
        p = tl.sum(tl.where(n_idx == n, probs0, 0.0))
        acc0a = tl.fma(p, xa, acc0a)
        acc0b = tl.fma(p, xb, acc0b)
        if NUM_Q > 1:
            p = tl.sum(tl.where(n_idx == n, probs1, 0.0))
            acc1a = tl.fma(p, xa, acc1a)
            acc1b = tl.fma(p, xb, acc1b)
        if NUM_Q > 2:
            p = tl.sum(tl.where(n_idx == n, probs2, 0.0))
            acc2a = tl.fma(p, xa, acc2a)
            acc2b = tl.fma(p, xb, acc2b)
    store = (NormW, Out)
    rest = (T, row_off, da, db, mask_a, mask_b, norm_eps)
    _row_store(acc0a, acc0b, inv_sum0, *store, q0, *rest, D=D, APPLY_NORM=APPLY_NORM)
    if NUM_Q > 1:
        _row_store(
            acc1a, acc1b, inv_sum1, *store, q0 + 1, *rest, D=D, APPLY_NORM=APPLY_NORM
        )
    if NUM_Q > 2:
        _row_store(
            acc2a, acc2b, inv_sum2, *store, q0 + 2, *rest, D=D, APPLY_NORM=APPLY_NORM
        )


def attn_res(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    normalize_values: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mix `[*stack, last (+ addend)]` with each pseudo-query.

    `queries` are fp32 `(Q, D)`, already scaled by `D**-0.5`; each fp32
    mix is RMS-normalized with its row of `norm_weight` `(Q, D)`. Returns
    `(Q, T, D)` in `last.dtype`, or the fp32 mixes without `norm_weight`.
    """
    num_tokens, d = last.shape
    num_stack = stack.shape[0]
    num_q = queries.shape[0]
    assert last.is_contiguous() and queries.is_contiguous()
    assert queries.dtype == torch.float32
    assert stack.stride(1) == d and stack.stride(2) == 1
    if addend is not None:
        assert addend.is_contiguous() and addend.shape == last.shape
    apply_norm = norm_weight is not None
    if norm_weight is None:
        norm_weight = queries  # unread
    assert norm_weight.shape == queries.shape and norm_weight.is_contiguous()
    out_dtype = last.dtype if apply_norm else torch.float32
    out = torch.empty((num_q, num_tokens, d), dtype=out_dtype, device=last.device)
    args = (
        stack,
        last,
        addend,
        queries,
        norm_weight,
        out,
        stack.stride(0),
        num_tokens,
        eps,
        norm_eps,
    )
    meta = dict(
        D=d,
        N_STACK=num_stack,
        HAS_ADDEND=addend is not None,
        NORMALIZE=normalize_values,
        APPLY_NORM=apply_norm,
        BLOCK_N=triton.next_power_of_2(num_stack + 1),
        enable_fp_fusion=False,
    )
    # The queries of a token run back to back and share its sources in L2.
    grid = (num_q, num_tokens)
    small = num_tokens * num_q <= 256
    if small or num_q <= 3:
        block_a = triton.next_power_of_2(d + 1) // 2
        block_b = max(triton.next_power_of_2(d - block_a), 16)
        # Above 256 rows with up to 3 queries: one program per token for all
        # its queries, with four warps (more programs per CU; 0.55-0.9x the
        # time of eight). Larger query counts run the three-pass tiled kernel.
        nq = 1 if small else num_q
        _attn_res_row_kernel[(num_q // nq, num_tokens)](
            *args,
            **meta,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            NUM_Q=nq,
            num_warps=8 if small else 4,
        )
    else:
        _attn_res_kernel[grid](*args, **meta, BLOCK_D=1024, num_warps=4)
    return out
