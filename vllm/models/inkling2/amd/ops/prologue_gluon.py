# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 attention prologue in Gluon: the work of `sconv.attention_prologue`
in one launch, one program per token and column chunk of its row of the
sheared relative-logit table, with the same outputs bit for bit.

- The K and V short convolutions of all KV heads of the token (taps from the
  forward's rows or the paged conv cache), the conv-cache write, the K clip
  and V RMS norm and the FP8 KV insert, and the q clip, as the Triton kernel
  computes them (its reduction orders replayed).
- The token's `E + 256` relative logits per head: the clipped r^T stays in
  registers as the MFMA's B operand; 32-row blocks of `rel_proj` come from a
  transposed copy of the `shift_rel_proj` table, `(8, W, d_rel)`, straight
  into the A operand in 16-byte loads (its k columns stored in `KPERM` order,
  r permuted alike, so each 32x32x8 k-step still sums k 0-7, then 8-15); the
  padding (-inf) is computed from the token's shift, not loaded; the result
  is rounded in 2 VALU and stored through an LDS layout conversion in
  16-byte stores along the table row.

The Triton kernel launches small per-role programs (a 4-token conv tile, one
token's q, one 256-column block of one token's logits), latency-bound, each
reloading `rel_proj` (71 us of its 178 us per 4k call without the logits).
Here the store-bound logits overlap the latency-bound conv and q inside each
program. MI300X, isolated, Inkling 2 Mini's shapes: 4,096-token chunk + 455
decode rows 178 -> 129 us (1.39x), window layers 1.41x, two and four 4k
chunks 1.39x and 1.45x, decode 455 and 230 rows 1.22x and 1.08x (graph
replay). Steps under `MIN_TOKENS` tokens keep the Triton kernel.
"""

import functools

import torch

from vllm.platforms import current_platform

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
except ImportError:  # a Triton without Gluon
    gluon = None

# Storage order of `rel_proj`'s k columns in the transposed table: a lane of
# the A operand (k_width 8) holds positions 0-7 or 8-15, which a k-step of
# the 32x32x8 MFMA splits into its first and second 4: logical k 0-3 and 4-7
# go to step 0 as in the Triton kernel's k_width 4 operands.
KPERM = (0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15)
# Warps per program and table columns per warp and iteration.
NUM_WARPS = 2
BLOCK_Y = 64
# Below this many tokens the Triton kernel is faster: one program per token
# leaves the GPU latency-bound (MI300X graph replay: 0.70-0.93x at 5-180
# tokens, 1.00-1.06x at 220, 1.06-1.17x at 240-280).
MIN_TOKENS = 224


@functools.cache
def supported() -> bool:
    """gfx942 with Gluon (the kernel uses CDNA3 buffer ops and MFMA)."""
    if gluon is None:
        return False
    if not current_platform.is_rocm():
        return False
    arch = torch.cuda.get_device_properties(0).gcnArchName
    return arch.split(":")[0] == "gfx942"


def applies(
    num_q_heads: int, num_kv_heads: int, head_dim: int, d_rel: int, extent: int
) -> bool:
    """Shapes the kernel takes: Inkling2-Mini's (24 q heads of 128, 8 KV
    heads, d_rel 16, extent 1024)."""
    return (
        num_q_heads <= 32
        and num_kv_heads & (num_kv_heads - 1) == 0
        and head_dim == 128
        and d_rel == 16
        and (extent + 256) % (NUM_WARPS * BLOCK_Y * 10) == 0
    )


def prologue_tables(
    shifted: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor, dynamic: bool
):
    """The layer's constant inputs of `attention_prologue`: the transposed
    `shift_rel_proj` table `(8, W, d_rel)` in `KPERM` order, and for static
    convs the `(dim, W)` taps transposed to `(W, dim)`."""
    d_rel = shifted.shape[1] - 1
    proj_t = shifted[:, :d_rel].transpose(1, 2)[:, :, list(KPERM)].contiguous()
    if dynamic:
        return proj_t, None, None
    return proj_t, k_weight.t().contiguous(), v_weight.t().contiguous()


if gluon is not None:
    _RNE_ASM = gl.constexpr("""
v_bfe_u32 $1, $2, 16, 1
v_add3_u32 $0, $2, $1, $3
""")

    @gluon.jit
    def _rne_hi(x):
        """fp32 -> bf16, round to nearest even, in 2 VALU (the compiler's
        conversion also tests for NaN: the prologue's values are finite or -inf)."""
        out, _ = gl.inline_asm_elementwise(
            asm=_RNE_ASM,
            constraints="=&v,=&v,v,v",
            args=[x.to(gl.uint32, bitcast=True), 0x7FFF],
            dtype=(gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )
        return (out >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)

    @gluon.jit
    def _row_sumsq(
        y,
        H: gl.constexpr,
        D: gl.constexpr,
        NW: gl.constexpr,
        CL: gl.constexpr,
        DYNAMIC: gl.constexpr,
    ):
        """Per-row sum of squares of `y` `[H, D]` in the order of the Triton
        prologue's compiled reductions, so K and V round as there."""
        if DYNAMIC:
            # `[4 tokens, D]` tiles, d = 64 r + 16 w + l (registers r, lanes l,
            # warps w): r in-thread, the 16 lanes, then the 4 warps as a
            # butterfly (xor 2, then 1). r and w are registers of RED here.
            RED: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
            s4 = gl.reshape(gl.convert_layout(y * y, RED), [H, 2, 4, 16])
            s2 = gl.sum(gl.sum(s4, axis=1), axis=2)
            a, b = gl.split(gl.permute(gl.reshape(s2, [H, 2, 2]), [0, 2, 1]))
            c0, c1 = gl.split(a + b)
            out = gl.convert_layout(c0 + c1, gl.SliceLayout(1, CL))
        else:
            # Static: each row in one warp, consecutive pairs in-thread, then the
            # 64 lanes.
            RED_S: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
            out = gl.convert_layout(
                gl.sum(gl.convert_layout(y * y, RED_S), axis=1), gl.SliceLayout(1, CL)
            )
        return out

    @gluon.jit
    def _conv_kv(
        t,
        x_ptr,
        stride_x,
        w_ptr,
        stride_w0,
        stride_w1,
        dyn_ptr,
        stride_dyn,
        cache_ptr,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        N,
        kvc_ptr,
        stride_kv_blk,
        stride_kv_n,
        stride_kv_h,
        kv_block_size,
        block_table_ptr,
        stride_bt,
        max_blocks,
        slot,
        pos,
        req,
        qstart,
        kv_slot,
        scale,
        clip_threshold,
        clip_eps,
        norm_eps,
        IS_V: gl.constexpr,
        H: gl.constexpr,
        D: gl.constexpr,
        W: gl.constexpr,
        DYNAMIC: gl.constexpr,
        CL: gl.constexpr,
        NW: gl.constexpr,
    ):
        head = gl.arange(0, H, layout=gl.SliceLayout(1, CL))
        d = gl.arange(0, D, layout=gl.SliceLayout(0, CL))
        coff = head[:, None] * D + d[None, :]
        kvcol = 1 if IS_V else 0
        cache_col = head[:, None] * stride_c_h + kvcol * D + d[None, :]
        valid = slot >= 0
        dtype: gl.constexpr = cache_ptr.dtype.element_ty
        t64 = t.to(gl.int64)
        cur = gl.amd.cdna3.buffer_load(x_ptr + t64 * stride_x, coff).to(dtype)
        if valid:
            cbase = (
                cache_ptr
                + (slot // N).to(gl.int64) * stride_c_blk
                + (slot % N).to(gl.int64) * stride_c_n
            )
            gl.amd.cdna3.buffer_store(cur, cbase, cache_col)
        acc = gl.zeros([H, D], gl.float32, layout=CL)
        for k in gl.static_range(W):
            lag = k if DYNAMIC else W - 1 - k
            src = pos - lag
            row = t - lag
            in_win = valid & (src >= 0)
            intra = in_win & (row >= qstart)
            cached = in_win & (row < qstart)
            xrow = x_ptr + gl.maximum(row, 0).to(gl.int64) * stride_x
            xt = (
                gl.amd.cdna3.buffer_load(
                    xrow, coff, mask=(coff >= 0) & intra, other=0.0
                )
                .to(dtype)
                .to(gl.float32)
            )
            safe_src = gl.maximum(src, 0)
            lblk = gl.minimum(safe_src // N, max_blocks - 1)
            blk = 0
            if cached:
                blk = gl.load(block_table_ptr + req.to(gl.int64) * stride_bt + lblk)
            crow = (
                cache_ptr
                + blk.to(gl.int64) * stride_c_blk
                + (safe_src % N).to(gl.int64) * stride_c_n
            )
            xt += gl.amd.cdna3.buffer_load(
                crow, cache_col, mask=(cache_col >= 0) & cached, other=0.0
            ).to(gl.float32)
            if DYNAMIC:
                w = gl.amd.cdna3.buffer_load(
                    w_ptr + lag * stride_w0, coff * stride_w1
                ).to(gl.float32)
                dyn = gl.amd.cdna3.buffer_load(
                    dyn_ptr + t64 * stride_dyn, head * W + lag
                ).to(gl.float32)
                w = w + dyn[:, None]
                if k == 0:  # noqa: SIM108
                    acc = xt * w
                else:
                    acc = gl.fma(xt, w, acc)
            else:
                # static taps transposed to [W, H * D] (`prologue_tables`)
                w = gl.amd.cdna3.buffer_load(w_ptr + k * (H * D), coff)
                w = w.to(dtype).to(gl.float32)
                acc = gl.fma(xt, w, acc)
        y = (acc + cur.to(gl.float32)) * scale
        y = y.to(x_ptr.dtype.element_ty).to(gl.float32)
        sum_sq = _row_sumsq(y, H, D, NW, CL, DYNAMIC)
        if IS_V:
            y = y * gl.rsqrt(gl.div_rn(sum_sq, D) + norm_eps)[:, None]
        else:
            norm = gl.where(sum_sq > 0, sum_sq * gl.rsqrt(sum_sq), 0.0)
            y = y * gl.minimum(gl.div_rn(clip_threshold, norm + clip_eps), 1.0)[:, None]
        if kv_slot >= 0:
            kbase = (
                kvc_ptr
                + (kv_slot // kv_block_size).to(gl.int64) * stride_kv_blk
                + (kv_slot % kv_block_size).to(gl.int64) * stride_kv_n
            )
            gl.amd.cdna3.buffer_store(
                y.to(kvc_ptr.dtype.element_ty),
                kbase,
                head[:, None] * stride_kv_h + d[None, :],
            )

    @gluon.jit(do_not_specialize=["max_blocks"])
    def _prologue_kernel(
        k_ptr,
        v_ptr,
        wk_ptr,
        wv_ptr,
        dk_ptr,
        dv_ptr,
        cache_ptr,
        key_cache_ptr,
        value_cache_ptr,
        kv_slot_ptr,
        pos_ptr,
        seq_idx_ptr,
        slot_ptr,
        block_table_ptr,
        qstart_ptr,
        stride_k,
        stride_v,
        stride_w0,
        stride_w1,
        stride_dk,
        stride_dv,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        stride_kv_blk,
        stride_kv_n,
        stride_kv_h,
        kv_block_size,
        stride_bt,
        max_blocks,
        N,
        scale,
        clip_threshold,
        clip_eps,
        norm_eps,
        q_ptr,
        r_ptr,
        q_scale_ptr,
        r_scale_ptr,
        tau_ptr,
        proj_t_ptr,
        q_out_ptr,
        rel_out_ptr,
        cu_seqlens_q_ptr,
        seq_lens_ptr,
        stride_q,
        stride_r,
        rel_threshold,
        H: gl.constexpr,
        D: gl.constexpr,
        W: gl.constexpr,
        DYNAMIC: gl.constexpr,
        HQ: gl.constexpr,
        D_REL: gl.constexpr,
        E: gl.constexpr,
        SW: gl.constexpr,
        HAS_TAU: gl.constexpr,
        LOCAL: gl.constexpr,
        NW: gl.constexpr,
        BY: gl.constexpr,
        YSPLIT: gl.constexpr,
    ):
        E_PAD: gl.constexpr = E + 256
        BW: gl.constexpr = BY * NW
        NB: gl.constexpr = E_PAD // BW // YSPLIT
        MFMA: gl.constexpr = gl.amd.AMDMFMALayout(
            version=3, instr_shape=[32, 32, 8], transposed=True, warps_per_cta=[NW, 1]
        )
        A_DOT: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=MFMA, k_width=8
        )
        B_DOT: gl.constexpr = gl.DotOperandLayout(
            operand_index=1, parent=MFMA, k_width=8
        )
        RL: gl.constexpr = gl.BlockedLayout([1, 2], [8, 8], [NW, 1], [1, 0])
        OUT: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [NW, 1], [0, 1])
        CL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NW, 1], [1, 0])
        QL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NW, 1], [1, 0])

        t = gl.program_id(0)
        ys_idx = gl.program_id(1)
        t64 = t.to(gl.int64)
        tau = 1.0
        if HAS_TAU:
            tau = gl.load(tau_ptr + t64)

        # Chunk 0 does the conv and the q clip; with 3+ chunks (small batches)
        # K, V and q go to chunks 0, 1 and 2 so no program carries all three.
        SPREAD: gl.constexpr = YSPLIT >= 3
        do_k = ys_idx == 0
        do_v = ys_idx == (1 if SPREAD else 0)
        do_q = ys_idx == (2 if SPREAD else 0)
        if do_k or do_v:
            slot = gl.load(slot_ptr + t64)
            pos = gl.load(pos_ptr + t64)
            req = gl.load(seq_idx_ptr + t64)
            qstart = gl.load(qstart_ptr + t64)
            kv_slot = gl.load(kv_slot_ptr + t64)
            if do_k:
                _conv_kv(
                    t,
                    k_ptr,
                    stride_k,
                    wk_ptr,
                    stride_w0,
                    stride_w1,
                    dk_ptr,
                    stride_dk,
                    cache_ptr,
                    stride_c_blk,
                    stride_c_h,
                    stride_c_n,
                    N,
                    key_cache_ptr,
                    stride_kv_blk,
                    stride_kv_n,
                    stride_kv_h,
                    kv_block_size,
                    block_table_ptr,
                    stride_bt,
                    max_blocks,
                    slot,
                    pos,
                    req,
                    qstart,
                    kv_slot,
                    scale,
                    clip_threshold,
                    clip_eps,
                    norm_eps,
                    False,
                    H,
                    D,
                    W,
                    DYNAMIC,
                    CL,
                    NW,
                )
            if do_v:
                _conv_kv(
                    t,
                    v_ptr,
                    stride_v,
                    wv_ptr,
                    stride_w0,
                    stride_w1,
                    dv_ptr,
                    stride_dv,
                    cache_ptr,
                    stride_c_blk,
                    stride_c_h,
                    stride_c_n,
                    N,
                    value_cache_ptr,
                    stride_kv_blk,
                    stride_kv_n,
                    stride_kv_h,
                    kv_block_size,
                    block_table_ptr,
                    stride_bt,
                    max_blocks,
                    slot,
                    pos,
                    req,
                    qstart,
                    kv_slot,
                    scale,
                    clip_threshold,
                    clip_eps,
                    norm_eps,
                    True,
                    H,
                    D,
                    W,
                    DYNAMIC,
                    CL,
                    NW,
                )
        if do_q:
            hq = gl.arange(0, 32, layout=gl.SliceLayout(1, QL))
            dq = gl.arange(0, D, layout=gl.SliceLayout(0, QL))
            q_offs = hq[:, None] * D + dq[None, :]
            q_mask = (q_offs >= 0) & (hq < HQ)[:, None]
            x = gl.amd.cdna3.buffer_load(
                q_ptr + t64 * stride_q, q_offs, mask=q_mask, other=0.0
            ).to(gl.float32)
            x = x * gl.amd.cdna3.buffer_load(
                q_scale_ptr, q_offs, mask=q_mask, other=0.0
            ).to(gl.float32)
            sum_sq = gl.sum(x * x, axis=1)
            norm = gl.where(sum_sq > 0, sum_sq * gl.rsqrt(sum_sq), 0.0)
            yq = (
                x * gl.minimum(gl.div_rn(clip_threshold, norm + clip_eps), 1.0)[:, None]
            )
            if HAS_TAU:
                yq = yq.to(gl.bfloat16).to(gl.float32) * tau
            gl.amd.cdna3.buffer_store(
                yq.to(q_out_ptr.dtype.element_ty),
                q_out_ptr + t64 * (HQ * D),
                q_offs,
                mask=q_mask,
            )

        seq = gl.load(seq_idx_ptr + t64)
        q_start = gl.load(cu_seqlens_q_ptr + seq)
        q_len = gl.load(cu_seqlens_q_ptr + seq + 1) - q_start
        q_idx = t - q_start
        posr = gl.load(seq_lens_ptr + seq) - q_len + q_idx
        tile_end = gl.minimum((q_idx // 128 + 1) * 128, q_len)
        diag = posr + E_PAD - gl.cdiv(posr - q_idx + tile_end, 128) * 128
        diag = gl.minimum(gl.maximum(diag, E + 1), E_PAD - 1)
        diag8 = diag // 8 * 8
        shift = diag - diag8
        ys = ys_idx * (NB * BW)
        y0 = E + 256 - diag8 + ys

        # r [32 heads, D_REL] clipped in kept's layout (its reduction order),
        # then k permuted (KPERM) and transposed into the B operand.
        h_r = gl.arange(0, 32, layout=gl.SliceLayout(1, RL))
        k_r = gl.arange(0, D_REL, layout=gl.SliceLayout(0, RL))
        r_offs = h_r[:, None] * D_REL + k_r[None, :]
        r_mask = (r_offs >= 0) & (h_r < HQ)[:, None]
        xr = gl.amd.cdna3.buffer_load(
            r_ptr + t64 * stride_r, r_offs, mask=r_mask, other=0.0
        ).to(gl.float32)
        xr = xr * gl.amd.cdna3.buffer_load(
            r_scale_ptr, r_offs, mask=r_mask, other=0.0
        ).to(gl.float32)
        sum_r = gl.sum(xr * xr, axis=1)
        norm_r = gl.where(sum_r > 0, sum_r * gl.rsqrt(sum_r), 0.0)
        yr = xr * gl.minimum(gl.div_rn(rel_threshold, norm_r + clip_eps), 1.0)[:, None]
        if HAS_TAU:
            yr = yr.to(gl.bfloat16).to(gl.float32) * tau
        yr = gl.reshape(
            gl.permute(gl.reshape(yr.to(gl.bfloat16), [32, 2, 2, 4]), [0, 2, 1, 3]),
            [32, D_REL],
        )
        b = gl.convert_layout(gl.permute(yr, [1, 0]), B_DOT)

        y_a = gl.arange(0, BW, layout=gl.SliceLayout(1, A_DOT))
        k_a = gl.arange(0, D_REL, layout=gl.SliceLayout(0, A_DOT))
        a_offs = y_a[:, None] * D_REL + k_a[None, :]
        y_m = gl.arange(0, BW, layout=gl.SliceLayout(1, MFMA))
        y_o = gl.arange(0, BW, layout=gl.SliceLayout(1, OUT))
        n_o = gl.arange(0, 32, layout=gl.SliceLayout(0, OUT))
        o_offs = n_o[None, :] * E_PAD + y_o[:, None]
        o_mask = (o_offs >= 0) & (n_o < HQ)[None, :]
        a_base = proj_t_ptr + (shift * SW + y0) * D_REL
        out_base = rel_out_ptr + t64 * (HQ * E_PAD) + ys
        zero = gl.zeros([BW, 32], gl.float32, layout=MFMA)
        neg_from = E + 256 + shift - y0
        far_to = 256 + shift - y0
        for i in range(NB):
            c0 = i * BW
            a = gl.amd.cdna3.buffer_load(a_base + c0 * D_REL, a_offs)
            yy = y_m + c0
            pad_inf = yy > neg_from
            if LOCAL:
                pad_inf = pad_inf | (yy <= far_to)
            padv = gl.where(pad_inf, float("-inf"), 0.0)
            acc = gl.amd.cdna3.mfma(a, b, zero) + padv[:, None]
            gl.amd.cdna3.buffer_store(
                gl.convert_layout(_rne_hi(acc), OUT), out_base + c0, o_offs, mask=o_mask
            )


def attention_prologue(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    tables: tuple,
    is_local: bool,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    clip_threshold: float,
    rel_threshold: float,
    norm_eps: float,
    clip_eps: float = 1e-6,
) -> None:
    """`sconv.attention_prologue` with the layer's `prologue_tables` in
    place of the `shift_rel_proj` table and `is_local` (window layers pad
    the logits past the extent): same arguments and outputs otherwise."""
    proj_t, k_taps, v_taps = tables
    num_tokens = kv_slot_mapping.shape[0]
    num_heads, head_dim = key_cache.shape[2:]
    num_q_heads, d_rel = r.shape[1:]
    extent = proj_t.shape[1] - 512
    assert k.stride(1) == v.stride(1) == 1 and cache.stride(3) == 1
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1 and q.stride(1) == head_dim
    assert r.stride(2) == 1 and r.stride(1) == d_rel
    assert q_out.is_contiguous() and rel_out.is_contiguous()
    assert rel_out.shape == (q.shape[0] + 128, num_q_heads, extent + 256)
    dynamic = k_dynamic is not None
    if dynamic:
        assert k_dynamic is not None and v_dynamic is not None
        assert k_dynamic.stride(1) == v_dynamic.stride(1) == 1
        width = k_weight.shape[0]
        dyn_strides = (k_dynamic.stride(0), v_dynamic.stride(0))
        w_args = (k_weight, v_weight, k_dynamic, v_dynamic)
    else:
        width = k_weight.shape[1]
        dyn_strides = (0, 0)
        # Unused placeholders keep the dynamic arguments typed alike.
        w_args = (k_taps, v_taps, k_taps, v_taps)
    # Column chunks per token: enough programs to fill the GPU at decode
    # sizes, 2 for long chunks (MI300X sweep).
    ys = 10 if num_tokens < 320 else 5 if num_tokens < 2048 else 2
    _prologue_kernel[(num_tokens, ys)](
        k,
        v,
        *w_args,
        cache,
        key_cache,
        value_cache,
        kv_slot_mapping,
        positions,
        seq_idx,
        slot_mapping,
        block_table,
        query_start,
        k.stride(0),
        v.stride(0),
        k_weight.stride(0),
        k_weight.stride(1),
        *dyn_strides,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.shape[1],
        block_table.stride(0),
        block_table.shape[1],
        cache.shape[2],
        (width * (2 if dynamic else 1) + 1) ** -0.5,
        clip_threshold,
        clip_eps,
        norm_eps,
        q,
        r,
        q_scale,
        r_scale,
        tau if tau is not None else q_scale,
        proj_t,
        q_out,
        rel_out,
        cu_seqlens_q,
        seq_lens,
        q.stride(0),
        r.stride(0),
        rel_threshold,
        H=num_heads,
        D=head_dim,
        W=width,
        DYNAMIC=dynamic,
        HQ=num_q_heads,
        D_REL=d_rel,
        E=extent,
        SW=proj_t.shape[1],
        HAS_TAU=tau is not None,
        LOCAL=is_local,
        NW=NUM_WARPS,
        BY=BLOCK_Y,
        YSPLIT=ys,
        num_warps=NUM_WARPS,
        enable_fp_fusion=False,
    )
