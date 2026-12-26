# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# The verify-step math is adapted from TensorRT-LLM's
# `tensorrt_llm/_torch/modules/fla/cached_replay.py` (NVIDIA/TensorRT-LLM PR #16464,
# Apache-2.0), re-addressed to vLLM's ReplaySSM ring and trackers.
"""ReplaySSM for gated delta net (GDN) speculative decoding.

The baseline speculative-decode kernel stores the full `[HV, V, K]` recurrent state
after every verified token, so the next step can resume from the last accepted one.
ReplaySSM keeps the state at a checkpoint `h0` and caches, for each token since that
checkpoint, the solved delta-rule update `d` (`[HV, V]`), the L2-normalized key `k`
(`[H, K]`) and the cumulative log-decay `G` from the checkpoint (`[HV]`). The state
after the first `n` cached rows is

    h_n = exp(G[n-1]) * h0 + sum_{j<n} exp(G[n-1] - G[j]) * k_j d_j^T,

so a verify step reads `h0` and the short history and writes only the new rows.

The rings are the `(d, k, g)` tensors of the GDN ReplaySSM page, head-major as for
standard decode (`d_cache [HV, R, V]`, `k_cache [H, R, K]`, `g_cache [HV, R]`), but
`g` holds the cumulative log-decay `G` instead of per-token gates. Ring and trackers
follow the Mamba2 ReplaySSM contract (`replayssm_utils`): per physical state slot,
`ring_start` is the oldest live row and `num_committed` the number of accepted rows
since the checkpoint; rows live at `(ring_start + j) % R` with `R = B + 1 + T`. A
verify step of `q` tokens appends its rows after the committed ones. If
`num_committed + q > B` it also folds the committed rows into `h0` (the checkpoint
flush) and stores its rows' `G` relative to the new checkpoint. The runner advances
the trackers after rejection sampling with the same predicate.
"""

import torch

from vllm.model_executor.layers.mamba.ops.replayssm_config import (
    get_replayssm_config,
    replayssm_materialize_num_programs,
)
from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_spec import (
    _tl_dtype,
    replayssm_active_span,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    calc_rows_per_block,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

# fp32 operands of the 16-bit dots are split into `hi + lo / LO_SCALE`. Scaling
# the residual (exact) before its cast keeps it a normal fp16 down to
# |x| = 2**-14, so the pair carries about 22 bits whatever the state's scale;
# unscaled, the residual underflows for |x| < 2**-3. A sum of dots with a `lo`
# operand is multiplied by LO_UNSCALE.
LO_SCALE = tl.constexpr(2048.0)
LO_UNSCALE = tl.constexpr(1.0 / 2048.0)


@triton.jit
def _split_hi_lo(x, DOT_DTYPE: tl.constexpr):
    hi = x.to(DOT_DTYPE)
    lo = ((x - hi.to(tl.float32)) * LO_SCALE).to(DOT_DTYPE)
    return hi, lo


@triton.jit
def _gated_rms_norm(
    o,
    z,
    norm_weight,
    o_v,
    eps,
    OUT_DTYPE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    norm_single_row=None,
):
    """The gated RMSNorm of `layer_norm_fwd` (one group per head) on a
    `[rows, V]` output tile that spans the whole head, with gate tile `z`.
    `o` is rounded to the output dtype first, as the separate norm reads it."""
    x = o.to(OUT_DTYPE).to(tl.float32)
    z = z.to(tl.float32)
    z = tl.sigmoid(z) if ACTIVATION == "sigmoid" else z * tl.sigmoid(z)
    if not NORM_BEFORE_GATE:
        x *= z
    if (
        norm_single_row is not None
        and tl.target_info.cuda_capability_geq(10)
        and OUT_DTYPE.primitive_bitwidth == 16
        and x.shape[1] == 128
    ):
        # Match layer_norm_fwd's f32x2 reduction in the MMA layout. It sums
        # even/odd elements separately in loads of 4 (one row) or 8.
        squares = tl.reshape(x * x, (x.shape[0], 16, 2, 2, 2))
        pairs = tl.sum(squares, axis=3)
        if norm_single_row:
            quads = tl.sum(pairs, axis=3)
            sum_sq = tl.sum(tl.sum(quads, axis=1), axis=1)
        else:
            octets = tl.sum(tl.sum(pairs, axis=2), axis=2)
            sum_sq = tl.sum(octets, axis=1)
    else:
        sum_sq = tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(sum_sq / x.shape[1] + eps)
    y = x * rstd[:, None] * tl.load(norm_weight + o_v).to(tl.float32)[None, :]
    if NORM_BEFORE_GATE:
        y *= z
    return y


# Slot indices come from the CUDA-graph buffer, block-table views or gathered
# rows, so their stride changes between batches; specializing on it would
# compile new variants while serving.
@triton.jit(do_not_specialize=["stride_slot_indices"])
def _gdn_replayssm_verify_kernel(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    d_cache,
    k_cache,
    g_cache,
    ring_start,
    num_committed,
    slot_indices,
    cu_seqlens,
    out,
    gate,
    norm_weight,
    stride_slot_indices,
    stride_ring_start,
    stride_num_committed,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_d_slot,
    stride_k_slot,
    stride_g_slot,
    stride_gate_row,
    scale,
    norm_eps,
    norm_single_row,
    T: tl.constexpr,
    LOGICAL_WINDOW: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    STATE_FP32: tl.constexpr,
    STATE_BF16: tl.constexpr,
    RING_FP32: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    FUSE_NORM: tl.constexpr,
    NORM_ACTIVATION: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
):
    # One flat axis (grid y is capped at 65535); value tiles of a head stay
    # adjacent in launch order.
    NV: tl.constexpr = V // BV
    i_nh, i_v = tl.program_id(0) // NV, tl.program_id(0) % NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    # Dots run in the 16-bit ring dtype (fp16 or bf16, the SSM state dtype).
    # With fp32 rings (an fp32 state) they run in fp16, and the dots that feed
    # the stored rows and the checkpoint also add the scaled fp16 residuals of
    # both operands (hi*hi + (hi*lo + lo*hi) * LO_UNSCALE), close to fp32. q
    # only reaches the output and takes one pass.

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    slot = tl.load(slot_indices + i_n * stride_slot_indices).to(tl.int64)
    n_tok = eos - bos
    if n_tok <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    o_hist = tl.arange(0, BH)
    mask_t = o_t < n_tok
    p_out = out + ((bos + o_t[:, None]) * HV + i_hv) * V + o_v[None, :]

    if slot == PAD_SLOT_ID:
        tl.store(
            p_out, tl.zeros([BT, BV], dtype=out.dtype.element_ty), mask=mask_t[:, None]
        )
        return

    # The trackers are page-strided views (the in-page ring trackers); `slot`
    # is int64, so the offsets are too.
    start = tl.load(ring_start + slot * stride_ring_start)
    committed = tl.load(num_committed + slot * stride_num_committed)
    # h0 tile as [K, BV] (the cache stores [HV, V, K]).
    p_h0 = (
        state
        + slot * stride_state_slot
        + i_hv * V * K
        + o_k[:, None]
        + o_v[None, :] * K
    )
    # An fp32 state at BV=64 reads h0 first, which keeps the kernel within the
    # register file; otherwise it is read after the ring.
    if STATE_FP32 and BV > 32:
        b_h = tl.load(p_h0)
    # New tokens: post-conv q/k/v from the packed projection, raw gates from a/b.
    rows = bos + o_t
    p_qkv = mixed_qkv + rows[:, None] * stride_qkv_row
    b_q = tl.load(p_qkv + i_h * K + o_k[None, :], mask=mask_t[:, None], other=0)
    b_k = tl.load(p_qkv + (H + i_h) * K + o_k[None, :], mask=mask_t[:, None], other=0)
    b_v = tl.load(
        p_qkv + 2 * H * K + i_hv * V + o_v[None, :], mask=mask_t[:, None], other=0
    ).to(tl.float32)
    if FUSE_NORM:
        # Loaded with v so its latency hides behind the solve.
        b_z = tl.load(
            gate + rows[:, None] * stride_gate_row + i_hv * V + o_v[None, :],
            mask=mask_t[:, None],
            other=0,
        )
    x = tl.load(a + rows * stride_a_row + i_hv, mask=mask_t, other=0.0).to(tl.float32)
    x += tl.load(dt_bias + i_hv).to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_g = tl.where(mask_t, neg_A * softplus, 0.0)
    b_beta = tl.load(b + rows * stride_b_row + i_hv, mask=mask_t, other=0.0)
    b_beta = tl.where(mask_t, tl.sigmoid(b_beta.to(tl.float32)), 0.0)

    flush = (committed + n_tok) > LOGICAL_WINDOW
    is_hist = o_hist < committed
    hist_rows = ((start + o_hist) % R).to(tl.int64)

    d_base = d_cache + slot * stride_d_slot + i_hv * R * V
    k_base = k_cache + slot * stride_k_slot + i_h * R * K
    g_base = g_cache + slot * stride_g_slot + i_hv * R

    # All BH rows are in the ring (modulo R), so read them unmasked and zero
    # the ones past the committed rows (they may hold anything). g_start, the
    # cumulative gate at the last committed row, comes from the same read.
    b_kh = tl.load(k_base + hist_rows[:, None] * K + o_k[None, :])
    b_kh = tl.where(is_hist[:, None], b_kh, 0.0).to(b_kh.dtype)
    b_dh = tl.load(d_base + hist_rows[:, None] * V + o_v[None, :])
    b_dh = tl.where(is_hist[:, None], b_dh, 0.0).to(b_dh.dtype)
    b_Gh = tl.where(is_hist, tl.load(g_base + hist_rows), 0.0)
    g_start = tl.sum(tl.where(o_hist == committed - 1, b_Gh, 0.0), 0)

    b_kf = b_k.to(tl.float32)
    b_qf = b_q.to(tl.float32)
    b_kf = b_kf * tl.rsqrt(tl.sum(b_kf * b_kf, 1) + 1e-6)[:, None]
    b_qf = b_qf * (tl.rsqrt(tl.sum(b_qf * b_qf, 1) + 1e-6) * scale)[:, None]
    b_kn, b_kn_lo = _split_hi_lo(b_kf, DOT_DTYPE)
    b_qn = b_qf.to(DOT_DTYPE)

    b_G_local = tl.cumsum(b_g, 0)
    b_G = g_start + b_G_local

    if not (STATE_FP32 and BV > 32):
        b_h = tl.load(p_h0)
    if STATE_FP32:
        b_h_hi, b_h_lo = _split_hi_lo(b_h, DOT_DTYPE)
        b_kh0 = tl.dot(b_kn_lo, b_h_hi, tl.dot(b_kn, b_h_lo))
        b_kh0 = tl.dot(b_kn, b_h_hi, b_kh0 * LO_UNSCALE)
        b_qh0 = tl.dot(b_qn, b_h_hi, tl.dot(b_qn, b_h_lo) * LO_UNSCALE)
    elif STATE_BF16:
        # Read h0 as is, with q and k in bf16 (as TensorRT-LLM does).
        b_kh0 = tl.dot(b_kf.to(tl.bfloat16), b_h)
        b_qh0 = tl.dot(b_qf.to(tl.bfloat16), b_h)
    else:
        b_kh0 = tl.dot(b_kn, b_h)
        b_qh0 = tl.dot(b_qn, b_h)

    hist_decay = tl.exp(b_G[:, None] - b_Gh[None, :])
    if RING_FP32:
        b_kh_hi, b_kh_lo = _split_hi_lo(b_kh, DOT_DTYPE)
        b_dh_hi, b_dh_lo = _split_hi_lo(b_dh, DOT_DTYPE)
        b_kk_hist = tl.dot(b_kn_lo, tl.trans(b_kh_hi), tl.dot(b_kn, tl.trans(b_kh_lo)))
        b_kk_hist = tl.dot(b_kn, tl.trans(b_kh_hi), b_kk_hist * LO_UNSCALE)
    else:
        b_kh_hi, b_dh_hi = b_kh, b_dh
        b_kk_hist = tl.dot(b_kn, tl.trans(b_kh))
    if STATE_FP32 and flush:
        # Fold the committed rows into the checkpoint. Each program owns its
        # [K, BV] tile of h0, so the in-place store races with no reader.
        # An fp32 state folds here, from a re-read h0, so its fp32 tile is not
        # live across the history dots; 16-bit states fold at the end.
        b_Dc = (
            b_dh.to(tl.float32)
            * tl.where(is_hist, tl.exp(g_start - b_Gh), 0.0)[:, None]
        )
        b_Dc_hi, b_Dc_lo = _split_hi_lo(b_Dc, DOT_DTYPE)
        b_kht = tl.trans(b_kh_hi)
        # The decayed h0 starts the accumulator, scaled like the residual dots
        # (exact), so the h0 tile is not live across them.
        b_hc = tl.load(p_h0).to(tl.float32) * (tl.exp(g_start) * LO_SCALE)
        b_hc = tl.dot(b_kht, b_Dc_lo, b_hc)
        if RING_FP32:
            b_hc = tl.dot(tl.trans(b_kh_lo), b_Dc_hi, b_hc)
        b_hc = tl.dot(b_kht, b_Dc_hi, b_hc * LO_UNSCALE)
        tl.store(p_h0, b_hc.to(p_h0.dtype.element_ty))
    b_k_hist_coeff = tl.where(is_hist[None, :], b_kk_hist * hist_decay, 0.0)
    b_q_hist_coeff = tl.where(
        is_hist[None, :], tl.dot(b_qn, tl.trans(b_kh_hi)) * hist_decay, 0.0
    )
    if RING_FP32:
        b_c_hi, b_c_lo = _split_hi_lo(b_k_hist_coeff, DOT_DTYPE)
        b_k_hist = tl.dot(b_c_lo, b_dh_hi, tl.dot(b_c_hi, b_dh_lo))
        b_k_hist = tl.dot(b_c_hi, b_dh_hi, b_k_hist * LO_UNSCALE)
    else:
        b_k_hist = tl.dot(b_k_hist_coeff.to(DOT_DTYPE), b_dh)
    b_q_hist = tl.dot(b_q_hist_coeff.to(DOT_DTYPE), b_dh_hi)

    b_rhs = b_beta[:, None] * (b_v - tl.exp(b_G)[:, None] * b_kh0 - b_k_hist)
    new_decay = tl.exp(b_G[:, None] - b_G[None, :])
    if RING_FP32:
        b_kk = tl.dot(b_kn_lo, tl.trans(b_kn), tl.dot(b_kn, tl.trans(b_kn_lo)))
        b_kk = tl.dot(b_kn, tl.trans(b_kn), b_kk * LO_UNSCALE)
    else:
        b_kk = tl.dot(b_kn, tl.trans(b_kn))
    b_A = tl.where(
        o_t[:, None] > o_t[None, :],
        b_beta[:, None] * b_kk * new_decay,
        0.0,
    )
    # Forward substitution on the strictly lower T x T system (T <= 8).
    b_D = tl.zeros([BT, BV], dtype=tl.float32)
    for row in range(T):
        row_mask = o_t == row
        rhs_row = tl.sum(tl.where(row_mask[:, None], b_rhs, 0.0), axis=0)
        a_row = tl.sum(tl.where(row_mask[:, None], b_A, 0.0), axis=0)
        d_row = rhs_row - tl.sum(a_row[:, None] * b_D, axis=0)
        b_D += tl.where(row_mask[:, None], d_row[None, :], 0.0)

    b_q_new_coeff = tl.where(
        o_t[:, None] >= o_t[None, :], tl.dot(b_qn, tl.trans(b_kn)) * new_decay, 0.0
    )
    b_q_new = tl.zeros([BT, BV], dtype=tl.float32)
    for row in range(T):
        row_mask = o_t == row
        coeff_row = tl.sum(tl.where(row_mask[:, None], b_q_new_coeff, 0.0), axis=0)
        q_new_row = tl.sum(coeff_row[:, None] * b_D, axis=0)
        b_q_new += tl.where(row_mask[:, None], q_new_row[None, :], 0.0)
    b_o = tl.exp(b_G)[:, None] * b_qh0 + b_q_hist + b_q_new
    if FUSE_NORM:
        b_o = _gated_rms_norm(
            b_o,
            b_z,
            norm_weight,
            o_v,
            norm_eps,
            out.dtype.element_ty,
            NORM_ACTIVATION,
            NORM_BEFORE_GATE,
            norm_single_row,
        )
    tl.store(p_out, b_o.to(out.dtype.element_ty), mask=mask_t[:, None])

    # Append this step's rows after the committed ones. After a flush they belong
    # to the new checkpoint, so their decay is local to this step.
    w_rows = ((start + committed + o_t) % R).to(tl.int64)
    tl.store(
        d_base + w_rows[:, None] * V + o_v[None, :],
        b_D.to(d_cache.dtype.element_ty),
        mask=mask_t[:, None],
    )
    if i_v == 0:
        tl.store(g_base + w_rows, tl.where(flush, b_G_local, b_G), mask=mask_t)
        if i_hv % (HV // H) == 0:
            tl.store(
                k_base + w_rows[:, None] * K + o_k[None, :],
                b_kf.to(k_cache.dtype.element_ty),
                mask=mask_t[:, None],
            )

    if not STATE_FP32 and flush:
        # Fold the committed rows into the checkpoint. Each program owns its
        # [K, BV] tile of h0, so the in-place store races with no reader.
        b_Dc = (
            b_dh.to(tl.float32)
            * tl.where(is_hist, tl.exp(g_start - b_Gh), 0.0)[:, None]
        )
        # A 16-bit state needs no scaled residual: unscaled, the three terms
        # accumulate in one chain, with no rescale between the dots.
        b_Dc_hi = b_Dc.to(DOT_DTYPE)
        b_Dc_lo = (b_Dc - b_Dc_hi.to(tl.float32)).to(DOT_DTYPE)
        b_kht = tl.trans(b_kh_hi)
        b_hc = (
            b_h.to(tl.float32) * tl.exp(g_start)
            + tl.dot(b_kht, b_Dc_hi)
            + tl.dot(b_kht, b_Dc_lo)
        )
        if RING_FP32:
            b_hc += tl.dot(tl.trans(b_kh_lo), b_Dc_hi) * LO_UNSCALE
        tl.store(p_h0, b_hc.to(p_h0.dtype.element_ty))


@triton.jit
def _split_rows(x, BT: tl.constexpr):
    """[2*BT, N] -> (rows [0, BT), rows [BT, 2*BT))."""
    N: tl.constexpr = x.shape[1]
    return tl.split(tl.permute(tl.reshape(x, (2, BT, N)), (1, 2, 0)))


@triton.jit(do_not_specialize=["stride_slot_indices"])
def _gdn_replayssm_verify_fp32_kernel(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    d_cache,
    k_cache,
    g_cache,
    ring_start,
    num_committed,
    slot_indices,
    cu_seqlens,
    out,
    gate,
    norm_weight,
    stride_slot_indices,
    stride_ring_start,
    stride_num_committed,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_d_slot,
    stride_k_slot,
    stride_g_slot,
    stride_gate_row,
    scale,
    norm_eps,
    T: tl.constexpr,
    LOGICAL_WINDOW: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    BKF: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    FUSE_NORM: tl.constexpr,
    NORM_ACTIVATION: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
):
    """The verify step of `_gdn_replayssm_verify_kernel` in fp32 FMAs, for fp32
    states with many rows.

    One warp per program streams its `[BV, K]` tile of h0 in K chunks. V is the
    last axis of every product, so it spans the lanes while the token and K
    axes stay in each thread: the K sums are register FMA chains, with no
    tensor-core operand splits or cross-lane reductions.
    """
    BKH: tl.constexpr = 16  # K chunk of the history-key pass
    BKD: tl.constexpr = 8  # history rows per chunk of the history read
    NV: tl.constexpr = V // BV
    i_nh, i_v = tl.program_id(0) // NV, tl.program_id(0) % NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    n_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if n_tok <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    o_hist = tl.arange(0, BH)
    mask_t = o_t < n_tok
    p_out = out + ((bos + o_t[:, None]) * HV + i_hv) * V + o_v[None, :]

    slot = tl.load(slot_indices + i_n * stride_slot_indices).to(tl.int64)
    if slot == PAD_SLOT_ID:
        tl.store(
            p_out, tl.zeros([BT, BV], dtype=out.dtype.element_ty), mask=mask_t[:, None]
        )
        return

    start = tl.load(ring_start + slot * stride_ring_start)
    committed = tl.load(num_committed + slot * stride_num_committed)
    flush = (committed + n_tok) > LOGICAL_WINDOW
    is_hist = o_hist < committed
    hist_rows = ((start + o_hist) % R).to(tl.int64)
    last_row = ((start + committed - 1 + R) % R).to(tl.int64)

    d_base = d_cache + slot * stride_d_slot + i_hv * R * V
    k_base = k_cache + slot * stride_k_slot + i_h * R * K
    g_base = g_cache + slot * stride_g_slot + i_hv * R
    b_Gh = tl.load(g_base + hist_rows, mask=is_hist, other=0.0)
    g_start = tl.load(g_base + last_row, mask=committed > 0, other=0.0)

    rows = bos + o_t
    if FUSE_NORM:
        # Loaded up front so its latency hides behind the solve.
        b_z = tl.load(
            gate + rows[:, None] * stride_gate_row + i_hv * V + o_v[None, :],
            mask=mask_t[:, None],
            other=0,
        )
    x = tl.load(a + rows * stride_a_row + i_hv, mask=mask_t, other=0.0).to(tl.float32)
    x += tl.load(dt_bias + i_hv).to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_g = tl.where(mask_t, neg_A * softplus, 0.0)
    b_beta = tl.load(b + rows * stride_b_row + i_hv, mask=mask_t, other=0.0)
    b_beta = tl.where(mask_t, tl.sigmoid(b_beta.to(tl.float32)), 0.0)
    b_G_local = tl.cumsum(b_g, 0)
    b_G = g_start + b_G_local

    # The new queries and keys as one operand X = [q; k] of 2*BT rows.
    o_x = tl.arange(0, 2 * BT)
    x_t = o_x % BT
    x_is_k = o_x >= BT
    mask_x = x_t < n_tok
    p_x = (
        mixed_qkv
        + (bos + x_t)[:, None] * stride_qkv_row
        + (i_h + tl.where(x_is_k, H, 0))[:, None] * K
    )
    b_x = tl.load(p_x + o_k[None, :], mask=mask_x[:, None], other=0).to(tl.float32)
    x_norm = tl.rsqrt(tl.sum(b_x * b_x, 1) + 1e-6) * tl.where(x_is_k, 1.0, scale)
    # G of each X row.
    b_Gx = g_start + tl.sum(
        tl.where(o_t[None, :] <= x_t[:, None], b_g[None, :], 0.0), axis=1
    )
    write_k = (i_v == 0) & (i_hv % (HV // H) == 0)
    w_rows_x = ((start + committed + x_t) % R).to(tl.int64)

    # X against the history keys and itself (no h0): a short pass, which also
    # appends the new keys to the ring.
    o_kh = tl.arange(0, BKH)
    acc_hx = tl.zeros([2 * BT, BH], dtype=tl.float32)  # X K_hist^T
    acc_xx = tl.zeros([2 * BT, 2 * BT], dtype=tl.float32)  # X X^T
    for i_k in range(K // BKH):
        o_c = i_k * BKH + o_kh
        b_xc = tl.load(p_x + o_c[None, :], mask=mask_x[:, None], other=0)
        b_xc = b_xc.to(tl.float32) * x_norm[:, None]
        b_kht = tl.load(
            k_base + hist_rows[None, :] * K + o_c[:, None],
            mask=is_hist[None, :],
            other=0,
        ).to(tl.float32)
        acc_hx += tl.sum(b_xc[:, :, None] * b_kht[None, :, :], axis=1)
        acc_xx += tl.sum(b_xc[:, :, None] * tl.trans(b_xc)[None, :, :], axis=1)
        if write_k:
            tl.store(
                k_base + w_rows_x[:, None] * K + o_c[None, :],
                b_xc.to(k_cache.dtype.element_ty),
                mask=(x_is_k & mask_x)[:, None],
            )

    # X h0^T over the [K, BV] tile of h0 (the cache stores [HV, V, K]).
    p_h0 = state + slot * stride_state_slot + i_hv * V * K + o_v[None, :] * K
    o_kc = tl.arange(0, BK)
    acc_h = tl.zeros([2 * BT, BV], dtype=tl.float32)
    for i_k in tl.range(K // BK, num_stages=NUM_STAGES):
        o_c = i_k * BK + o_kc
        b_xc = tl.load(p_x + o_c[None, :], mask=mask_x[:, None], other=0)
        b_xc = b_xc.to(tl.float32) * x_norm[:, None]
        b_ht = tl.load(p_h0 + o_c[:, None]).to(tl.float32)
        acc_h += tl.sum(b_xc[:, :, None] * b_ht[None, :, :], axis=1)

    # X through the live state:
    # x S = exp(G_x) x h0 + sum_j exp(G_x - G_j) (x . k_j) d_j,
    # the history term in chunks of BKD rows, like the h0 term.
    hist_coeff = tl.where(
        is_hist[None, :], acc_hx * tl.exp(b_Gx[:, None] - b_Gh[None, :]), 0.0
    )
    hist_coeff = tl.reshape(hist_coeff, (2 * BT, BH // BKD, BKD))
    o_cd = tl.arange(0, BH // BKD)
    o_kd = tl.arange(0, BKD)
    b_y = acc_h * tl.exp(b_Gx)[:, None]
    for c in tl.static_range(BH // BKD):
        coeff_c = tl.sum(tl.where(o_cd[None, :, None] == c, hist_coeff, -0.0), axis=1)
        rows_c = c * BKD + o_kd
        b_dc = tl.load(
            d_base + ((start + rows_c) % R).to(tl.int64)[:, None] * V + o_v[None, :],
            mask=(rows_c < committed)[:, None],
            other=0,
        ).to(tl.float32)
        b_y += tl.sum(coeff_c[:, :, None] * b_dc[None, :, :], axis=1)
    q_read, k_read = _split_rows(b_y, BT)
    # X K_new^T: the columns of the keys.
    _, xk = _split_rows(acc_xx, BT)
    b_qk, b_kk = _split_rows(tl.trans(xk), BT)

    b_v = tl.load(
        mixed_qkv
        + rows[:, None] * stride_qkv_row
        + 2 * H * K
        + i_hv * V
        + o_v[None, :],
        mask=mask_t[:, None],
        other=0,
    ).to(tl.float32)
    b_rhs = b_beta[:, None] * (b_v - k_read)
    new_decay = tl.exp(b_G[:, None] - b_G[None, :])
    b_A = tl.where(
        o_t[:, None] > o_t[None, :],
        b_beta[:, None] * b_kk * new_decay,
        0.0,
    )
    # Forward substitution on the strictly lower T x T system (T <= 4).
    b_D = tl.zeros([BT, BV], dtype=tl.float32)
    for row in range(T):
        row_mask = o_t == row
        rhs_row = tl.sum(tl.where(row_mask[:, None], b_rhs, 0.0), axis=0)
        a_row = tl.sum(tl.where(row_mask[:, None], b_A, 0.0), axis=0)
        d_row = rhs_row - tl.sum(a_row[:, None] * b_D, axis=0)
        b_D += tl.where(row_mask[:, None], d_row[None, :], 0.0)

    b_q_new_coeff = tl.where(o_t[:, None] >= o_t[None, :], b_qk * new_decay, 0.0)
    b_q_new = tl.zeros([BT, BV], dtype=tl.float32)
    for row in range(T):
        row_mask = o_t == row
        coeff_row = tl.sum(tl.where(row_mask[:, None], b_q_new_coeff, 0.0), axis=0)
        q_new_row = tl.sum(coeff_row[:, None] * b_D, axis=0)
        b_q_new += tl.where(row_mask[:, None], q_new_row[None, :], 0.0)
    b_o = q_read + b_q_new
    if FUSE_NORM:
        b_o = _gated_rms_norm(
            b_o,
            b_z,
            norm_weight,
            o_v,
            norm_eps,
            out.dtype.element_ty,
            NORM_ACTIVATION,
            NORM_BEFORE_GATE,
        )
    tl.store(p_out, b_o.to(out.dtype.element_ty), mask=mask_t[:, None])

    # Append this step's rows after the committed ones (the keys were written
    # above). After a flush they belong to the new checkpoint, so their decay is
    # local to this step.
    w_rows = ((start + committed + o_t) % R).to(tl.int64)
    tl.store(
        d_base + w_rows[:, None] * V + o_v[None, :],
        b_D.to(d_cache.dtype.element_ty),
        mask=mask_t[:, None],
    )
    if i_v == 0:
        tl.store(g_base + w_rows, tl.where(flush, b_G_local, b_G), mask=mask_t)

    if flush:
        # Fold the committed rows into h0 (the checkpoint flush):
        # h0' = exp(g_start) h0 + sum_j exp(g_start - G_j) k_j d_j^T.
        # Each program owns its [BV, K] tile of h0, so the in-place store
        # races with no reader.
        b_Dc = tl.load(
            d_base + hist_rows[:, None] * V + o_v[None, :],
            mask=is_hist[:, None],
            other=0,
        ).to(tl.float32)
        b_Dc *= tl.where(is_hist, tl.exp(g_start - b_Gh), 0.0)[:, None]
        h0_decay = tl.exp(g_start)
        o_kf = tl.arange(0, BKF)
        for i_k in range(K // BKF):
            o_c = i_k * BKF + o_kf
            b_ht = tl.load(p_h0 + o_c[:, None]).to(tl.float32) * h0_decay
            for j in tl.static_range(BH):
                # Row j of b_Dc is a register pick: the -0.0 fill folds away.
                dc_j = tl.sum(tl.where(o_hist[:, None] == j, b_Dc, -0.0), axis=0)
                k_j = tl.load(
                    k_base + ((start + j) % R).to(tl.int64) * K + o_c,
                    mask=j < committed,
                    other=0,
                ).to(tl.float32)
                b_ht += k_j[:, None] * dc_j[None, :]
            tl.store(p_h0 + o_c[:, None], b_ht.to(p_h0.dtype.element_ty))


def gdn_replayssm_verify_variant(
    num_requests: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    query_len: int,
    state_fp32: bool,
) -> tuple:
    """The kernel and launch config `gdn_replayssm_verify` runs for
    `num_requests` rows: `("fp32", block_v, block_k, block_k_fold, num_stages)`
    for the fp32 FMA kernel or `("tile", block_v)` for the whole-tile kernel
    (tiers in `replayssm_config`). The warmup compiles every variant."""
    return get_replayssm_config(
        "gdn_verify",
        num_state_heads=num_requests * num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        query_len=query_len,
        state_fp32=state_fp32,
    )


def gdn_replayssm_verify(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    ring_start: torch.Tensor,
    num_committed: torch.Tensor,
    slot_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    *,
    max_query_len: int,
    logical_window: int,
    scale: float,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_activation: str = "silu",
    norm_before_gate: bool = True,
) -> bool:
    """Verify `cu_seqlens.numel() - 1` speculative rows against their checkpoints.

    With `output_gate` and `norm_weight`, the kernel also applies the gated
    RMSNorm (`layer_norm_fwd` with one group per head) when a program covers a
    whole value head; returns whether `out` holds the normed output.

    Args:
        mixed_qkv: `[tokens, 2*H*K + HV*V]` post-conv q/k/v (row stride allowed).
        a: `[tokens, HV]` raw decay gate (row stride allowed).
        b: `[tokens, HV]` raw beta gate (row stride allowed).
        A_log: `[HV]` log decay rate.
        dt_bias: `[HV]` decay bias.
        state: `[slots, HV, V, K]` checkpoints (fp32, bf16 or fp16), updated in
            place on a checkpoint flush.
        d_cache: `[slots, HV, R, V]` solved updates in the SSM state dtype.
        k_cache: `[slots, H, R, K]` normalized keys, same dtype as `d_cache`.
        g_cache: `[slots, HV, R]` fp32 cumulative log-decay.
        ring_start: `[slots]` int32 oldest live ring row (read only); may be a
            strided view (the in-page ring trackers).
        num_committed: `[slots]` int32 accepted rows since the checkpoint
            (read only); may be a strided view like `ring_start`.
        slot_indices: `[N]` live state slot of each row (`NULL_BLOCK_ID` skips).
        cu_seqlens: `[N + 1]` token offsets of the rows.
        out: `[tokens, HV, V]` core output, before or after the gated RMSNorm.
        max_query_len: tokens per row `T` (num_spec + 1, at most 8).
        logical_window: replay history length `B` before a checkpoint flush.
        scale: query scale.
        output_gate: `[tokens, HV * V]` gate of the RMSNorm (row stride allowed).
        norm_weight: `[V]` RMSNorm weight.
        norm_eps: RMSNorm epsilon.
        norm_activation: gate activation, "silu" (or "swish") or "sigmoid".
        norm_before_gate: `norm(o) * act(gate)` if True, else `norm(o * act(gate))`.

    """
    num_requests = cu_seqlens.numel() - 1
    if num_requests == 0:
        return False
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = k_cache.shape[1]
    R = d_cache.shape[2]
    T = max_query_len
    assert 1 <= T <= 8 and logical_window >= T and logical_window + T <= R
    assert triton.next_power_of_2(K) == K and triton.next_power_of_2(V) == V
    assert mixed_qkv.shape[-1] == 2 * H * K + HV * V and mixed_qkv.stride(-1) == 1
    assert a.stride(-1) == 1 and b.stride(-1) == 1 and out.is_contiguous()
    assert state.shape[1:] == (HV, V, K) and state.stride()[1:] == (V * K, K, 1)
    assert d_cache.shape[1:] == (HV, R, V) and d_cache.stride()[1:] == (R * V, V, 1)
    assert k_cache.shape[1:] == (H, R, K) and k_cache.stride()[1:] == (R * K, K, 1)
    assert g_cache.shape[1:] == (HV, R) and g_cache.stride()[1:] == (R, 1)
    assert d_cache.dtype == k_cache.dtype and g_cache.dtype == torch.float32
    assert ring_start.dim() == 1 and num_committed.dim() == 1
    if output_gate is not None:
        assert norm_weight is not None and norm_weight.shape == (V,)
        assert output_gate.shape == (out.shape[0], HV * V)
        assert output_gate.stride(-1) == 1 and norm_weight.stride(-1) == 1
        if norm_activation == "swish":
            norm_activation = "silu"
        assert norm_activation in ("silu", "sigmoid")

    head_tiles = num_requests * HV
    state_fp32 = state.dtype == torch.float32
    ring_fp32 = d_cache.dtype == torch.float32
    variant = gdn_replayssm_verify_variant(num_requests, HV, K, V, T, state_fp32)
    # The norm reduces over the head, so a program must own all of it.
    fuse_norm = output_gate is not None and variant[1] == V
    args = (
        mixed_qkv,
        b,
        a,
        A_log,
        dt_bias,
        state,
        d_cache,
        k_cache,
        g_cache,
        ring_start,
        num_committed,
        slot_indices,
        cu_seqlens,
        out,
        output_gate if fuse_norm else None,
        norm_weight if fuse_norm else None,
        slot_indices.stride(0),
        ring_start.stride(0),
        num_committed.stride(0),
        mixed_qkv.stride(0),
        b.stride(0),
        a.stride(0),
        state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        output_gate.stride(0) if fuse_norm else 0,
        scale,
        norm_eps,
    )
    shape = dict(
        T=T,
        LOGICAL_WINDOW=logical_window,
        R=R,
        BT=max(triton.next_power_of_2(T), 2),
        # tl.dot needs a reduction dim of at least 16.
        BH=max(triton.next_power_of_2(logical_window), 16),
        H=H,
        HV=HV,
        K=K,
        V=V,
        PAD_SLOT_ID=NULL_BLOCK_ID,
        FUSE_NORM=fuse_norm,
        # Fixed without the norm, so callers that pass it select no new compile.
        NORM_ACTIVATION=norm_activation if fuse_norm else "silu",
        NORM_BEFORE_GATE=norm_before_gate or not fuse_norm,
    )

    if variant[0] == "fp32":
        _, block_v, block_k, block_k_fold, num_stages = variant
        _gdn_replayssm_verify_fp32_kernel[(head_tiles * (V // block_v),)](
            *args,
            **shape,
            BV=block_v,
            BK=block_k,
            BKF=block_k_fold,
            NUM_STAGES=num_stages,
            num_warps=1,
        )
        return fuse_norm

    block_v = variant[1]
    _gdn_replayssm_verify_kernel[(head_tiles * (V // block_v),)](
        *args,
        fuse_norm and calc_rows_per_block(out.shape[0] * HV, out.device) == 1,
        **shape,
        BV=block_v,
        DOT_DTYPE=tl.float16 if ring_fp32 else _tl_dtype(d_cache.dtype),
        STATE_FP32=state_fp32,
        STATE_BF16=state.dtype == torch.bfloat16,
        RING_FP32=ring_fp32,
        num_warps=4,
        num_stages=1,
    )
    return fuse_norm


@triton.jit
def _gdn_replayssm_materialize_tile(
    state_ptrs,
    state_slot_strides,
    d_cache_ptrs,
    d_cache_slot_strides,
    k_cache_ptrs,
    k_cache_slot_strides,
    g_cache_ptrs,
    g_cache_slot_strides,
    ring_start_ptr,
    replay_prefix_len_ptr,
    req,
    src,
    dst,
    pid_l,
    pid_hv,
    STATE_DTYPE: tl.constexpr,
    RING_DTYPE: tl.constexpr,
    R: tl.constexpr,
    BH: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    RING_FP32: tl.constexpr,
):
    """Write one (layer, value head x value tile) of `src`'s checkpoint
    advanced by a ring prefix into `dst`."""
    NV: tl.constexpr = V // BV
    i_hv = pid_hv // NV
    i_v = pid_hv % NV
    i_h = i_hv // (HV // H)

    state = tl.load(state_ptrs + pid_l).to(tl.pointer_type(STATE_DTYPE))
    state_stride = tl.load(state_slot_strides + pid_l)
    d_cache = tl.load(d_cache_ptrs + pid_l).to(tl.pointer_type(RING_DTYPE))
    k_cache = tl.load(k_cache_ptrs + pid_l).to(tl.pointer_type(RING_DTYPE))
    g_cache = tl.load(g_cache_ptrs + pid_l).to(tl.pointer_type(tl.float32))

    start = tl.load(ring_start_ptr + req)
    n = tl.load(replay_prefix_len_ptr + req)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_hist = tl.arange(0, BH)
    is_hist = o_hist < n
    rows = ((start + o_hist) % R).to(tl.int64)

    offs = i_hv * V * K + o_k[:, None] + o_v[None, :] * K
    b_h = tl.load(state + src * state_stride + offs).to(tl.float32)
    d_base = d_cache + src * tl.load(d_cache_slot_strides + pid_l) + i_hv * R * V
    k_base = k_cache + src * tl.load(k_cache_slot_strides + pid_l) + i_h * R * K
    g_base = g_cache + src * tl.load(g_cache_slot_strides + pid_l) + i_hv * R
    b_kh = tl.load(
        k_base + rows[:, None] * K + o_k[None, :],
        mask=is_hist[:, None],
        other=0,
    )
    b_dh = tl.load(
        d_base + rows[:, None] * V + o_v[None, :],
        mask=is_hist[:, None],
        other=0,
    ).to(tl.float32)
    b_Gh = tl.load(g_base + rows, mask=is_hist, other=0.0)
    g_last = tl.load(g_base + ((start + n - 1 + R) % R), mask=n > 0, other=0.0)
    b_Dc = b_dh * tl.where(is_hist, tl.exp(g_last - b_Gh), 0.0)[:, None]
    b_Dc_hi, b_Dc_lo = _split_hi_lo(b_Dc, DOT_DTYPE)
    b_kh_hi, b_kh_lo = _split_hi_lo(b_kh, DOT_DTYPE)
    b_kht = tl.trans(b_kh_hi)
    # As in the verify kernel's fold: the decayed checkpoint starts the
    # accumulator, scaled like the residual dots.
    b_h = tl.dot(b_kht, b_Dc_lo, b_h * (tl.exp(g_last) * LO_SCALE))
    if RING_FP32:
        # fp32 rings: also the residual of the keys (see the verify kernel).
        b_h = tl.dot(tl.trans(b_kh_lo), b_Dc_hi, b_h)
    b_h = tl.dot(b_kht, b_Dc_hi, b_h * LO_UNSCALE)
    tl.store(state + dst * state_stride + offs, b_h.to(STATE_DTYPE))


@triton.jit(do_not_specialize=["num_reqs", "num_layers"])
def _gdn_replayssm_materialize_kernel(
    state_ptrs,
    state_slot_strides,
    d_cache_ptrs,
    d_cache_slot_strides,
    k_cache_ptrs,
    k_cache_slot_strides,
    g_cache_ptrs,
    g_cache_slot_strides,
    src_slots_ptr,
    dst_slots_ptr,
    ring_start_ptr,
    replay_prefix_len_ptr,
    active_request_indices_ptr,
    num_reqs,
    num_layers,
    STATE_DTYPE: tl.constexpr,
    RING_DTYPE: tl.constexpr,
    MAX_NUM_REQS: tl.constexpr,
    ACTIVE_BLOCK: tl.constexpr,
    R: tl.constexpr,
    BH: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    RING_FP32: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
):
    """Write `src`'s checkpoint advanced by a ring prefix into `dst`.

    Persistent: each program strides over the (active list entry, layer, value
    head x value tile) work items. The active span is read here, so a step
    without prefix snapshots is one short launch.
    """
    NUM_TILES: tl.constexpr = HV * (V // BV)
    items_per_req = num_layers * NUM_TILES
    num_items = (
        replayssm_active_span(active_request_indices_ptr, num_reqs, ACTIVE_BLOCK)
        * items_per_req
    )
    for item in range(tl.program_id(0), num_items, tl.num_programs(0)):
        pid_l = (item // NUM_TILES) % num_layers
        req = tl.load(active_request_indices_ptr + item // items_per_req)
        slot = pid_l * MAX_NUM_REQS + req
        active = req >= 0
        src = tl.load(src_slots_ptr + slot, mask=active, other=PAD_SLOT_ID).to(tl.int64)
        dst = tl.load(dst_slots_ptr + slot, mask=active, other=PAD_SLOT_ID).to(tl.int64)
        if (src != PAD_SLOT_ID) & (dst != PAD_SLOT_ID):
            _gdn_replayssm_materialize_tile(
                state_ptrs,
                state_slot_strides,
                d_cache_ptrs,
                d_cache_slot_strides,
                k_cache_ptrs,
                k_cache_slot_strides,
                g_cache_ptrs,
                g_cache_slot_strides,
                ring_start_ptr,
                replay_prefix_len_ptr,
                req,
                src,
                dst,
                pid_l,
                item % NUM_TILES,
                STATE_DTYPE,
                RING_DTYPE,
                R,
                BH,
                H,
                HV,
                K,
                V,
                BV,
                DOT_DTYPE,
                RING_FP32,
            )


def gdn_replayssm_materialize(
    state_ptrs: torch.Tensor,
    state_slot_strides: torch.Tensor,
    d_cache_ptrs: torch.Tensor,
    d_cache_slot_strides: torch.Tensor,
    k_cache_ptrs: torch.Tensor,
    k_cache_slot_strides: torch.Tensor,
    g_cache_ptrs: torch.Tensor,
    g_cache_slot_strides: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_prefix_len: torch.Tensor,
    active_request_indices: torch.Tensor,
    *,
    num_reqs: int,
    state_dtype: torch.dtype,
    ring_dtype: torch.dtype,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    ring_buffer_len: int,
    pad_slot_id: int = NULL_BLOCK_ID,
) -> None:
    """Publish canonical prefix states for every GDN layer in one launch.

    The tables hold one base pointer and slot stride (in elements) per layer;
    `src_slots`/`dst_slots` are `[layers, max_num_reqs]`; the first
    `num_reqs` entries of `active_request_indices` select requests (`-1`
    skips); `replay_prefix_len[req]` rows from `ring_start[req]` are folded.
    The grid does not depend on how many requests are active, which only the
    GPU knows.
    """
    num_layers, max_num_reqs = src_slots.shape
    assert 0 <= num_reqs <= max_num_reqs
    assert num_reqs <= active_request_indices.shape[0]
    if num_reqs == 0 or num_layers == 0:
        return
    block_v = min(head_v_dim, 64)
    ring_fp32 = ring_dtype == torch.float32
    num_tiles = num_v_heads * (head_v_dim // block_v)
    grid = (
        replayssm_materialize_num_programs(
            src_slots.device, num_reqs * num_layers * num_tiles
        ),
    )
    _gdn_replayssm_materialize_kernel[grid](
        state_ptrs,
        state_slot_strides,
        d_cache_ptrs,
        d_cache_slot_strides,
        k_cache_ptrs,
        k_cache_slot_strides,
        g_cache_ptrs,
        g_cache_slot_strides,
        src_slots,
        dst_slots,
        ring_start,
        replay_prefix_len,
        active_request_indices,
        num_reqs,
        num_layers,
        STATE_DTYPE=_tl_dtype(state_dtype),
        RING_DTYPE=_tl_dtype(ring_dtype),
        DOT_DTYPE=tl.float16 if ring_fp32 else _tl_dtype(ring_dtype),
        RING_FP32=ring_fp32,
        MAX_NUM_REQS=max_num_reqs,
        ACTIVE_BLOCK=triton.next_power_of_2(max_num_reqs),
        R=ring_buffer_len,
        BH=max(triton.next_power_of_2(ring_buffer_len), 16),
        H=num_k_heads,
        HV=num_v_heads,
        K=head_k_dim,
        V=head_v_dim,
        BV=block_v,
        PAD_SLOT_ID=pad_slot_id,
        num_warps=4,
    )
