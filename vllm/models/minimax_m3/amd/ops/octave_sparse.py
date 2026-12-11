# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Octave KV cache for MiniMax-M3 block-sparse GQA attention (ROCm, Triton).

Each (token, KV head) is one packed slot in the `rocm_octave` layout (see
vllm/v1/attention/ops/rocm_octave.py): sign flips plus a Walsh-Hadamard
transform, Lloyd-Max codes (4-bit K RoPE dims, 3-bit K NoPE dims, 3- or 4-bit
V) and fp16 scales. Scores are computed in the rotated space (q is rotated like
K) and the attention output is rotated back like V. The rotations are dense
`head_dim x head_dim` matrices applied with one GEMM per call.

Decode reads the packed rows of the selected blocks directly (split-K over the
top-k, then a merge that also rotates the output back). Prefill dequantizes its
requests' pages once into fp8 K/V planes in AITER's shuffled page-16 layout,
writes the step's own rows from their exact values, and runs AITER's sparse
paged-attention prefill on them.
"""

import functools
import math

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.models.minimax_m3.common.ops.sparse_attn import SPARSE_BLOCK_SIZE
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops import rocm_octave as ro

_LUT_ONE = tl.constexpr(64.0)


@functools.cache
def _rotation(head_dim: int, block: int, device_str: str) -> torch.Tensor:
    """M with rotate(x) == x @ M; its transpose rotates back."""
    eye = torch.eye(head_dim, dtype=torch.float32, device=device_str)
    return ro.rotate(eye, ro.signs(head_dim, device_str), block).contiguous()


def _rot_v(fmt: ro.OctaveFormat, device: torch.device) -> torch.Tensor:
    return _rotation(fmt.head_size, ro.v_block(fmt.head_size), str(device))


@functools.cache
def _signed_rotation(head_dim: int, block: int, device_str: str) -> torch.Tensor:
    """The rotation scaled by sqrt(block): exactly +-1, so bf16 holds it."""
    return (_rotation(head_dim, block, device_str) * math.sqrt(block)).to(
        torch.bfloat16
    )


def _rotate_bf16(x: torch.Tensor, block: int, inverse: bool = False) -> torch.Tensor:
    """rotate(x) (or its inverse) of bf16 rows with one bf16 GEMM."""
    d = x.shape[-1]
    m = _signed_rotation(d, block, str(x.device)).to(x.dtype)
    x2 = x.reshape(-1, d)
    out = torch.empty_like(x2)
    torch.addmm(out, x2, m.t() if inverse else m, beta=0, alpha=block**-0.5, out=out)
    return out.view(x.shape)


# ---------------------------------------------------------------------------
# Codebooks (rocm_octave.LUT); both are antisymmetric.
# ---------------------------------------------------------------------------
@triton.jit
def _lut_val(c, BITS: tl.constexpr):
    if BITS == 3:
        m = tl.where(c < 4, c, 7 - c)
        v = tl.where(
            m < 2, tl.where(m < 1, -127.0, -79.0), tl.where(m < 3, -45.0, -14.0)
        )
        return tl.where(c < 4, v, -v)
    m = tl.where(c < 8, c, 15 - c)
    v = tl.where(
        m < 4,
        tl.where(m < 2, tl.where(m < 1, -126.0, -95.0), tl.where(m < 3, -74.0, -58.0)),
        tl.where(m < 6, tl.where(m < 5, -43.0, -30.0), tl.where(m < 7, -18.0, -6.0)),
    )
    return tl.where(c < 8, v, -v)


@triton.jit
def _quant(x, rms, BITS: tl.constexpr):
    """Nearest Lloyd-Max code of x / rms (torch.bucketize on the midpoints)."""
    if BITS == 3:
        y = x / rms * 59.0
        c = (y > -103.0).to(tl.int32) + (y > -62.0).to(tl.int32)
        c += (y > -29.5).to(tl.int32) + (y > 0.0).to(tl.int32)
        c += (y > 29.5).to(tl.int32) + (y > 62.0).to(tl.int32)
        c += (y > 103.0).to(tl.int32)
        return c
    y = x / rms * 46.0
    c = (y > -110.5).to(tl.int32) + (y > -84.5).to(tl.int32)
    c += (y > -66.0).to(tl.int32) + (y > -50.5).to(tl.int32)
    c += (y > -36.5).to(tl.int32) + (y > -24.0).to(tl.int32)
    c += (y > -12.0).to(tl.int32) + (y > 0.0).to(tl.int32)
    c += (y > 12.0).to(tl.int32) + (y > 24.0).to(tl.int32)
    c += (y > 36.5).to(tl.int32) + (y > 50.5).to(tl.int32)
    c += (y > 66.0).to(tl.int32) + (y > 84.5).to(tl.int32)
    c += (y > 110.5).to(tl.int32)
    return c


# ---------------------------------------------------------------------------
# Store: K/V [T, H, D] -> packed slots by slot_mapping. Each row is rotated
# with one GEMM (the rotation is +-1 / sqrt(block)), written out (the exact
# rows a prefill step reuses), and packed from that copy.
# Head 128 with 64 RoPE dims only.
# ---------------------------------------------------------------------------
@triton.jit
def _block_scale(src, ok, DB: tl.constexpr, N: tl.constexpr, BITS: tl.constexpr):
    """(rms, stored scale) of dims [DB, DB + N): x . x_hat == |x|^2."""
    x = tl.load(
        src[:, None] + DB + tl.arange(0, N)[None, :], mask=ok[:, None], other=0.0
    )
    ss = tl.sum(x * x, axis=1)
    rms = tl.maximum(tl.sqrt(ss / N), 1e-12)
    dot = tl.sum(x * _lut_val(_quant(x, rms[:, None], BITS), BITS), axis=1)
    return rms, tl.where(dot > 0, ss / tl.maximum(dot, 1e-30), 0.0) * _LUT_ONE


@triton.jit
def _pack4(src, dst, ok, rms, DB: tl.constexpr, NDIMS: tl.constexpr):
    """4-bit plane of dims DB.. (byte j: dims 8(j//4)+j%4 and +4)."""
    j = tl.arange(0, NDIMS // 2)
    lo_d = DB + 8 * (j // 4) + (j % 4)
    xl = tl.load(src[:, None] + lo_d[None, :], mask=ok[:, None], other=0.0)
    xh = tl.load(src[:, None] + 4 + lo_d[None, :], mask=ok[:, None], other=0.0)
    c = _quant(xl, rms[:, None], 4) | (_quant(xh, rms[:, None], 4) << 4)
    tl.store(dst[:, None] + j[None, :], c.to(tl.uint8), mask=ok[:, None])


@triton.jit
def _pack3(src, dst, ok, rms, DB: tl.constexpr, NDIMS: tl.constexpr):
    """3-bit planes of dims DB..: 2-bit plane (NDIMS/4 bytes) then 1-bit."""
    NL: tl.constexpr = NDIMS // 4
    NH: tl.constexpr = NDIMS // 8
    j = tl.arange(0, NL)
    i4 = tl.arange(0, 4)
    d = DB + 16 * (j // 4)[:, None] + 4 * i4[None, :] + (j % 4)[:, None]
    x = tl.load(src[:, None, None] + d[None, :, :], mask=ok[:, None, None], other=0.0)
    c = _quant(x, rms[:, None, None], 3)
    lo = tl.sum((c & 3) << (2 * i4)[None, None, :], axis=2)
    tl.store(dst[:, None] + j[None, :], lo.to(tl.uint8), mask=ok[:, None])
    j = tl.arange(0, NH)
    i8 = tl.arange(0, 8)
    d = DB + 32 * (j // 4)[:, None] + 4 * i8[None, :] + (j % 4)[:, None]
    x = tl.load(src[:, None, None] + d[None, :, :], mask=ok[:, None, None], other=0.0)
    c = _quant(x, rms[:, None, None], 3)
    hi = tl.sum(((c >> 2) & 1) << i8[None, None, :], axis=2)
    tl.store(dst[:, None] + NL + j[None, :], hi.to(tl.uint8), mask=ok[:, None])


@triton.jit
def _octave_store_kernel(
    k_ptr,  # [T, H, D] (last dim contiguous)
    v_ptr,
    rk_ptr,  # [D, D] +-1 (bf16): rotate(x) == x @ rk * K_SCALE
    rv_ptr,
    kr_ptr,  # out: rotated K/V [T, H, D] fp32
    vr_ptr,
    cache_ptr,  # uint8 [num_blocks, H, block_size, slot]
    slot_mapping_ptr,
    num_tokens,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_c_blk,
    stride_c_h,
    stride_c_tok,
    NUM_KV_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    KR: tl.constexpr,
    VB: tl.constexpr,
    K_SCALE: tl.constexpr,
    V_SCALE: tl.constexpr,
    BT: tl.constexpr,
):
    KN: tl.constexpr = D - KR
    OFF_KN: tl.constexpr = KR // 2
    OFF_V: tl.constexpr = OFF_KN + KN * 3 // 8
    OFF_SC: tl.constexpr = OFF_V + D * VB // 8
    h = tl.program_id(1)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < num_tokens
    slot = tl.load(slot_mapping_ptr + t, mask=tm, other=-1).to(tl.int64)
    ok = tm & (slot >= 0)
    slot = tl.maximum(slot, 0)
    row = (
        cache_ptr
        + (slot // PAGE) * stride_c_blk
        + h * stride_c_h
        + (slot % PAGE) * stride_c_tok
    )
    d = tl.arange(0, D)
    t64 = t.to(tl.int64)
    xk = tl.load(
        k_ptr + t64[:, None] * stride_kt + h * stride_kh + d[None, :],
        mask=tm[:, None],
        other=0.0,
    )
    xv = tl.load(
        v_ptr + t64[:, None] * stride_vt + h * stride_vh + d[None, :],
        mask=tm[:, None],
        other=0.0,
    )
    r = d[:, None] * D + d[None, :]
    yk = tl.dot(xk, tl.load(rk_ptr + r)) * K_SCALE
    yv = tl.dot(xv, tl.load(rv_ptr + r)) * V_SCALE
    src_k = kr_ptr + (t64 * NUM_KV_HEADS + h) * D
    src_v = vr_ptr + (t64 * NUM_KV_HEADS + h) * D
    tl.store(src_k[:, None] + d[None, :], yk, mask=tm[:, None])
    tl.store(src_v[:, None] + d[None, :], yv, mask=tm[:, None])
    tl.debug_barrier()
    rms, sc = _block_scale(src_k, ok, 0, KR, 4)
    _pack4(src_k, row, ok, rms, 0, KR)
    tl.store((row + OFF_SC).to(tl.pointer_type(tl.float16)), sc.to(tl.float16), mask=ok)
    rms, sc = _block_scale(src_k, ok, KR, KN, 3)
    _pack3(src_k, row + OFF_KN, ok, rms, KR, KN)
    tl.store(
        (row + OFF_SC + 2).to(tl.pointer_type(tl.float16)), sc.to(tl.float16), mask=ok
    )
    rms, sc = _block_scale(src_v, ok, 0, D, VB)
    if VB == 4:
        _pack4(src_v, row + OFF_V, ok, rms, 0, D)
    else:
        _pack3(src_v, row + OFF_V, ok, rms, 0, D)
    tl.store(
        (row + OFF_SC + 4).to(tl.pointer_type(tl.float16)), sc.to(tl.float16), mask=ok
    )


def octave_store(
    key: torch.Tensor,  # [T, H, D]
    value: torch.Tensor,
    cache: torch.Tensor,  # uint8 [num_blocks, H, block_size, slot]
    slot_mapping: torch.Tensor,
    fmt: ro.OctaveFormat,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack K/V into the cache; returns the exact rotated fp32 K/V rows."""
    t, h, d = key.shape
    assert d == 128 and fmt.k_wide_dim == 64, "Octave store: head 128, rope 64"
    kr = torch.empty(t, h, d, dtype=torch.float32, device=key.device)
    vr = torch.empty_like(kr)
    if t == 0:
        return kr, vr
    kb, vb = fmt.k_rotation_block, ro.v_block(d)
    bt = 16
    _octave_store_kernel[(triton.cdiv(t, bt), h)](
        key,
        value,
        _signed_rotation(d, kb, str(key.device)).to(key.dtype),
        _signed_rotation(d, vb, str(key.device)).to(key.dtype),
        kr,
        vr,
        cache,
        slot_mapping,
        t,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        NUM_KV_HEADS=h,
        PAGE=cache.shape[2],
        D=d,
        KR=fmt.k_wide_dim,
        VB=fmt.v_bits,
        K_SCALE=kb**-0.5,
        V_SCALE=vb**-0.5,
        BT=bt,
        num_warps=4,
    )
    return kr, vr


# ---------------------------------------------------------------------------
# Decode: split-K over the selected blocks. Slot bytes are loaded as row tiles
# and unpacked to natural dim order in registers; q is rotated in the kernel
# and the merge rotates the output back. Head 128 with 64 RoPE dims only.
# ---------------------------------------------------------------------------
@triton.jit
def _unpack4(rows, ok, OFF: tl.constexpr, NDIMS: tl.constexpr, N: tl.constexpr):
    """4-bit codes [N, NDIMS] (natural order) of the plane at byte OFF."""
    NB: tl.constexpr = NDIMS // 2
    b = tl.load(
        rows[:, None] + OFF + tl.arange(0, NB)[None, :], mask=ok[:, None], other=0
    ).to(tl.int32)
    b = tl.reshape(b, (N, NB // 4, 1, 4))
    sh = tl.reshape(4 * tl.arange(0, 2), (1, 1, 2, 1))
    return tl.reshape((b >> sh) & 15, (N, NDIMS))


@triton.jit
def _unpack3(rows, ok, OFF: tl.constexpr, NDIMS: tl.constexpr, N: tl.constexpr):
    """3-bit codes [N, NDIMS] (natural order) of the planes at byte OFF."""
    NL: tl.constexpr = NDIMS // 4
    NH: tl.constexpr = NDIMS // 8
    W: tl.constexpr = NDIMS // 32
    lo = tl.load(
        rows[:, None] + OFF + tl.arange(0, NL)[None, :], mask=ok[:, None], other=0
    ).to(tl.int32)
    hi = tl.load(
        rows[:, None] + OFF + NL + tl.arange(0, NH)[None, :], mask=ok[:, None], other=0
    ).to(tl.int32)
    lo = tl.reshape(lo, (N, W, 2, 1, 4))
    hi = tl.reshape(hi, (N, W, 1, 1, 4))
    lo2 = (lo >> tl.reshape(2 * tl.arange(0, 4), (1, 1, 1, 4, 1))) & 3
    hi1 = (hi >> tl.reshape(tl.arange(0, 8), (1, 1, 2, 4, 1))) & 1
    return tl.reshape(lo2 | (hi1 << 2), (N, NDIMS))


@triton.jit
def _octave_decode_kernel(
    q_ptr,  # [total_q, num_heads, D] (original space)
    rk_ptr,  # [D, D] +-1 (q dtype): rotate(x) == x @ rk * K_SCALE
    cache_ptr,  # uint8 [num_blocks, Hkv, 128, slot]
    t_ptr,  # [Hkv, total_q, topk]
    o_ptr,  # [CHUNKS, total_q, num_heads, D] fp32
    lse_ptr,  # [CHUNKS, total_q, num_heads]
    block_table_ptr,
    seq_lens,
    total_q,
    gqa_group_size,
    max_topk,
    sm_scale,
    decode_query_len,
    stride_qn,
    stride_qh,
    stride_c_blk,
    stride_c_h,
    stride_c_tok,
    stride_th,
    stride_tn,
    stride_tk,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_l_c,
    stride_l_b,
    stride_bt_b,
    HEAD_DIM: tl.constexpr,
    KR: tl.constexpr,
    VB: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    NUM_TOPK_CHUNKS: tl.constexpr,
    K_SCALE: tl.constexpr,
):
    KN: tl.constexpr = HEAD_DIM - KR
    OFF_KN: tl.constexpr = KR // 2
    OFF_V: tl.constexpr = OFF_KN + KN * 3 // 8
    OFF_SC: tl.constexpr = OFF_V + HEAD_DIM * VB // 8
    sm_scale_log2e = sm_scale * 1.4426950409 / _LUT_ONE
    pid_bc, pid_kh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bc % total_q
    pid_c = pid_bc // total_q
    req_id = pid_b // decode_query_len
    q_offset = pid_b - req_id * decode_query_len
    pid_h = pid_kh * gqa_group_size
    chunk = (max_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
    c_start = pid_c * chunk
    seq_len = tl.load(seq_lens + req_id)
    kv_len = tl.maximum(seq_len - decode_query_len + q_offset + 1, 0)
    num_blocks = (kv_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    c_end = tl.minimum(c_start + chunk, tl.minimum(max_topk, num_blocks))

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, HEAD_DIM)
    off_h = tl.arange(0, BLOCK_SIZE_H)
    h_mask = off_h < gqa_group_size
    bt_row = block_table_ptr + req_id * stride_bt_b
    q = tl.load(
        q_ptr
        + pid_b * stride_qn
        + (pid_h + off_h)[:, None] * stride_qh
        + off_d[None, :],
        mask=h_mask[:, None],
        other=0.0,
    )
    rk_rows = rk_ptr + off_d[:, None] * HEAD_DIM
    q_rope = tl.dot(q, tl.load(rk_rows + tl.arange(0, KR)[None, :])) * K_SCALE
    q_nope = tl.dot(q, tl.load(rk_rows + KR + tl.arange(0, KN)[None, :])) * K_SCALE
    q_rope = q_rope.to(tl.bfloat16)
    q_nope = q_nope.to(tl.bfloat16)
    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    lse_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, HEAD_DIM), dtype=tl.float32)
    idx_ptr = t_ptr + pid_kh * stride_th + pid_b * stride_tn + c_start * stride_tk
    for _ in tl.range(c_start, c_end):
        blk = tl.load(idx_ptr).to(tl.int32)
        idx_ptr = idx_ptr + stride_tk
        valid_blk = (blk >= 0) & (blk < num_blocks)
        safe_blk = tl.where(valid_blk, blk, 0)
        page = tl.load(bt_row + safe_blk).to(tl.int64)
        pos = safe_blk * BLOCK_SIZE_K + off_n
        pos_mask = (pos < kv_len) & valid_blk
        rows = (
            cache_ptr
            + page * stride_c_blk
            + pid_kh * stride_c_h
            + off_n.to(tl.int64) * stride_c_tok
        )
        kr = _lut_val(_unpack4(rows, pos_mask, 0, KR, BLOCK_SIZE_K), 4)
        kn = _lut_val(_unpack3(rows, pos_mask, OFF_KN, KN, BLOCK_SIZE_K), 3)
        sr = tl.load(
            (rows + OFF_SC).to(tl.pointer_type(tl.float16)), mask=pos_mask, other=0.0
        ).to(tl.float32)
        sn = tl.load(
            (rows + OFF_SC + 2).to(tl.pointer_type(tl.float16)),
            mask=pos_mask,
            other=0.0,
        ).to(tl.float32)
        qk = tl.dot(q_rope, tl.trans(kr.to(tl.bfloat16))) * sr[None, :]
        qk += tl.dot(q_nope, tl.trans(kn.to(tl.bfloat16))) * sn[None, :]
        qk = tl.where(pos_mask[None, :], qk * sm_scale_log2e, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(valid_blk, m_ij, 0.0)
        p = tl.where(pos_mask[None, :], tl.exp2(qk - m_safe[:, None]), 0.0)
        l_ij = tl.sum(p, axis=1)
        alpha = tl.where(valid_blk, tl.exp2(m_i - m_safe), 1.0)
        acc_o = acc_o * alpha[:, None]
        if VB == 4:
            vc = _lut_val(_unpack4(rows, pos_mask, OFF_V, HEAD_DIM, BLOCK_SIZE_K), 4)
        else:
            vc = _lut_val(_unpack3(rows, pos_mask, OFF_V, HEAD_DIM, BLOCK_SIZE_K), 3)
        vs = tl.load(
            (rows + OFF_SC + 4).to(tl.pointer_type(tl.float16)),
            mask=pos_mask,
            other=0.0,
        ).to(tl.float32)
        pv = (p * (vs * (1.0 / _LUT_ONE))[None, :]).to(tl.bfloat16)
        acc_o += tl.dot(pv, vc.to(tl.bfloat16))
        lse_ij = m_safe + tl.log2(tl.exp2(lse_i - m_safe) + l_ij)
        m_i = tl.where(valid_blk, m_safe, m_i)
        lse_i = tl.where(valid_blk, lse_ij, lse_i)
    scale = tl.where(lse_i > float("-inf"), tl.exp2(m_i - lse_i), 0.0)
    acc_o = acc_o * scale[:, None]
    tl.store(
        o_ptr
        + pid_c * stride_o_c
        + pid_b * stride_o_b
        + (pid_h + off_h)[:, None] * stride_o_h
        + off_d[None, :],
        acc_o,
        mask=h_mask[:, None],
    )
    tl.store(
        lse_ptr + pid_c * stride_l_c + pid_b * stride_l_b + pid_h + off_h,
        lse_i,
        mask=h_mask,
    )


@triton.jit
def _merge_unrotate_kernel(
    o_ptr,  # [C, total_q, num_heads, D] fp32
    lse_ptr,  # [C, total_q, num_heads]
    rvt_ptr,  # [D, D] fp32: unrotate(y) == y @ rvt
    out_ptr,  # [total_q, num_heads, D]
    num_heads,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_l_c,
    stride_l_b,
    stride_out_n,
    stride_out_h,
    HEAD_DIM: tl.constexpr,
    C: tl.constexpr,
    BH: tl.constexpr,
):
    pid_b = tl.program_id(0)
    h0 = tl.program_id(1) * BH
    off_c = tl.arange(0, C)
    off_h = h0 + tl.arange(0, BH)
    off_d = tl.arange(0, HEAD_DIM)
    h_mask = off_h < num_heads
    lse = tl.load(
        lse_ptr + off_c[:, None] * stride_l_c + pid_b * stride_l_b + off_h[None, :],
        mask=h_mask[None, :],
        other=float("-inf"),
    )
    lse_max = tl.max(lse, axis=0)
    w = tl.exp2(lse - tl.where(lse_max > float("-inf"), lse_max, 0.0)[None, :])
    w = w / tl.maximum(tl.sum(w, axis=0), 1e-30)[None, :]
    o = tl.load(
        o_ptr
        + off_c[:, None, None] * stride_o_c
        + pid_b * stride_o_b
        + off_h[None, :, None] * stride_o_h
        + off_d[None, None, :],
        mask=h_mask[None, :, None],
        other=0.0,
    )
    merged = tl.sum(o * w[:, :, None], axis=0)  # [BH, D]
    rvt = tl.load(rvt_ptr + off_d[:, None] * HEAD_DIM + off_d[None, :])
    out = tl.dot(merged, rvt)
    tl.store(
        out_ptr + pid_b * stride_out_n + off_h[:, None] * stride_out_h + off_d[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=h_mask[:, None],
    )


@torch.no_grad()
def octave_sparse_decode(
    q: torch.Tensor,  # [total_q, num_heads, D] (original space)
    cache: torch.Tensor,
    topk_idx: torch.Tensor,  # [Hkv, total_q, topk]
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, D]
    decode_query_len: int,
    fmt: ro.OctaveFormat,
) -> None:
    total_q, num_heads, d = q.shape
    assert d == 128 and fmt.k_wide_dim == 64, "Octave decode: head 128, rope 64"
    kb = fmt.k_rotation_block
    rk = _signed_rotation(d, kb, str(q.device)).to(q.dtype)
    rvt = _rot_v(fmt, q.device).t().contiguous()
    max_topk = topk_idx.shape[-1]
    target = max(1, min(max_topk, 256 // max(1, total_q * num_kv_heads)))
    chunks = 1 << (target.bit_length() - 1)
    o_part = torch.empty(
        chunks, total_q, num_heads, d, dtype=torch.float32, device=q.device
    )
    lse_part = torch.empty(
        chunks, total_q, num_heads, dtype=torch.float32, device=q.device
    )
    group = num_heads // num_kv_heads
    _octave_decode_kernel[(total_q * chunks, num_kv_heads)](
        q,
        rk,
        cache,
        topk_idx,
        o_part,
        lse_part,
        block_table,
        seq_lens,
        total_q,
        group,
        max_topk,
        sm_scale,
        decode_query_len,
        q.stride(0),
        q.stride(1),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        block_table.stride(0),
        HEAD_DIM=d,
        KR=fmt.k_wide_dim,
        VB=fmt.v_bits,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        BLOCK_SIZE_H=max(16, triton.next_power_of_2(group)),
        NUM_TOPK_CHUNKS=chunks,
        K_SCALE=kb**-0.5,
        num_warps=4,
    )
    bh = 16
    _merge_unrotate_kernel[(total_q, triton.cdiv(num_heads, bh))](
        o_part,
        lse_part,
        rvt,
        output,
        num_heads,
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        output.stride(0),
        output.stride(1),
        HEAD_DIM=d,
        C=chunks,
        BH=bh,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# Prefill: dequantize the prefill requests' pages (rotated space) into fp8 K/V
# planes in AITER's shuffled page-16 layout, with this step's own rows written
# from their exact values, and run the AITER sparse PA prefill on them.
#   K: [pages16, Hkv, D / 16, 16, 16]    V: [pages16, Hkv, 1, D, 16]
# ---------------------------------------------------------------------------
@triton.jit
def _octave_expand_kernel(
    cache_ptr,
    block_table_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_c_blk,
    stride_c_h,
    stride_c_tok,
    stride_bt_b,
    num_cache_blocks,
    pages_per_req,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    KR: tl.constexpr,
    VB: tl.constexpr,
    ROWS: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    KN: tl.constexpr = D - KR
    OFF_KN: tl.constexpr = KR // 2
    OFF_V: tl.constexpr = OFF_KN + KN * 3 // 8
    OFF_SC: tl.constexpr = OFF_V + D * VB // 8
    TILES: tl.constexpr = PAGE // ROWS
    r = tl.program_id(0)
    page = tl.program_id(1) // TILES
    tile = tl.program_id(1) % TILES
    h = tl.program_id(2)
    pb = tl.load(block_table_ptr + r * stride_bt_b + tl.minimum(page, TABLE_WIDTH - 1))
    if (page >= TABLE_WIDTH) | (pb < 0) | (pb >= num_cache_blocks):
        return
    toks = tile * ROWS + tl.arange(0, ROWS)
    ok = toks < PAGE
    rows = (
        cache_ptr
        + pb.to(tl.int64) * stride_c_blk
        + h * stride_c_h
        + toks.to(tl.int64) * stride_c_tok
    )
    sr = tl.load(
        (rows + OFF_SC).to(tl.pointer_type(tl.float16)), mask=ok, other=0.0
    ).to(tl.float32) * (1.0 / _LUT_ONE)
    sn = tl.load(
        (rows + OFF_SC + 2).to(tl.pointer_type(tl.float16)), mask=ok, other=0.0
    ).to(tl.float32) * (1.0 / _LUT_ONE)
    sv = tl.load(
        (rows + OFF_SC + 4).to(tl.pointer_type(tl.float16)), mask=ok, other=0.0
    ).to(tl.float32) * (1.0 / _LUT_ONE)
    kr = _lut_val(_unpack4(rows, ok, 0, KR, ROWS), 4) * sr[:, None]
    kn = _lut_val(_unpack3(rows, ok, OFF_KN, KN, ROWS), 3) * sn[:, None]
    if VB == 4:
        vv = _lut_val(_unpack4(rows, ok, OFF_V, D, ROWS), 4) * sv[:, None]
    else:
        vv = _lut_val(_unpack3(rows, ok, OFF_V, D, ROWS), 3) * sv[:, None]
    p16 = (r * pages_per_req + page).to(tl.int64) * (PAGE // 16) + toks // 16
    t = (toks % 16)[:, None]
    base = (p16 * NUM_KV_HEADS + h)[:, None] * (16 * D)
    dt = k_out_ptr.dtype.element_ty
    dk = tl.arange(0, KR)[None, :]
    tl.store(
        k_out_ptr + base + (dk // 16) * 256 + t * 16 + dk % 16,
        tl.clamp(kr, -FP8_MAX, FP8_MAX).to(dt),
        mask=ok[:, None],
    )
    dn = KR + tl.arange(0, KN)[None, :]
    tl.store(
        k_out_ptr + base + (dn // 16) * 256 + t * 16 + dn % 16,
        tl.clamp(kn, -FP8_MAX, FP8_MAX).to(dt),
        mask=ok[:, None],
    )
    dv = tl.arange(0, D)[None, :]
    vv = tl.clamp(vv, -FP8_MAX, FP8_MAX)
    tl.store(v_out_ptr + base + dv * 16 + t, vv.to(dt), mask=ok[:, None])


@torch.no_grad()
def octave_sparse_prefill(
    q: torch.Tensor,  # [total_q, num_heads, D]
    cache: torch.Tensor,
    topk_idx: torch.Tensor,  # [Hkv, total_q, topk]
    block_table: torch.Tensor,  # [num_prefills, max_blocks]
    query_req_id: torch.Tensor,  # [total_q]
    query_abs_pos: torch.Tensor,  # [total_q]
    max_seq_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    fmt: ro.OctaveFormat,
    exact: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """`exact` = this step's rotated K/V rows [total_q, Hkv, D], written over
    their quantized rows."""
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        minimax_m3_sparse_attn_prefill_aiter,
    )
    from vllm.platforms import current_platform

    assert num_kv_heads == 1, "AITER sparse PA prefill reads one KV head"
    num_reqs = block_table.shape[0]
    num_cache_blocks, _, page, _ = cache.shape
    d = fmt.head_size
    pages_per_req = triton.cdiv(max_seq_len, page)
    p16 = num_reqs * pages_per_req * (page // 16)
    fp8 = current_platform.fp8_dtype()
    fp8_max = get_fp8_min_max()[1]
    k_tmp = torch.empty(p16, num_kv_heads, d // 16, 16, 16, dtype=fp8, device=q.device)
    v_tmp = torch.empty(p16, num_kv_heads, 1, d, 16, dtype=fp8, device=q.device)
    rows = 32
    _octave_expand_kernel[(num_reqs, pages_per_req * (page // rows), num_kv_heads)](
        cache,
        block_table,
        k_tmp,
        v_tmp,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        block_table.stride(0),
        num_cache_blocks,
        pages_per_req,
        PAGE=page,
        TABLE_WIDTH=block_table.shape[1],
        NUM_KV_HEADS=num_kv_heads,
        D=d,
        KR=fmt.k_wide_dim,
        VB=fmt.v_bits,
        ROWS=rows,
        FP8_MAX=fp8_max,
        num_warps=4,
    )
    if exact is not None:
        k_ex, v_ex = exact
        pos = query_abs_pos.long()
        pg = (query_req_id.long() * pages_per_req + pos // page) * (page // 16) + (
            pos % page
        ) // 16
        t = pos % 16
        k_ex = k_ex.clamp(-fp8_max, fp8_max).view(-1, num_kv_heads, d // 16, 16)
        k_tmp[pg, :, :, t, :] = k_ex.to(fp8)
        v_tmp[pg, :, 0, :, t] = v_ex.clamp(-fp8_max, fp8_max).to(fp8)
    table = torch.arange(
        num_reqs * pages_per_req, device=q.device, dtype=torch.int32
    ).view(num_reqs, pages_per_req)
    one = torch.ones(1, dtype=torch.float32, device=q.device)
    qr = _rotate_bf16(q, fmt.k_rotation_block)
    out_rot = torch.empty_like(qr)
    minimax_m3_sparse_attn_prefill_aiter(
        qr,
        k_tmp,
        v_tmp,
        topk_idx,
        table,
        query_req_id,
        query_abs_pos,
        num_kv_heads,
        sm_scale,
        out_rot,
        one,
        one,
    )
    output.copy_(_rotate_bf16(out_rot, ro.v_block(d), inverse=True))
