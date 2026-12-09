# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MXFP6 (OCP MX E2M3 / E3M2) weight linear for AMD CDNA4 (gfx950) and
CDNA3 (gfx942).

gfx950 converts one 32-element MXFP6 block (32 packed 6-bit codes in six
dwords) with its E8M0 scale to bf16 in a single instruction
(`v_cvt_scalef32_pk32_bf16_{fp6,bf6}`); gfx942 has no MX conversion and does
it with VALU ops through fp16 (`_cvt_bf16_cdna3`). Either way the kernels
stream the 6-bit weight and convert in registers.

Storage keeps each block as the checkpoint's 24 bytes (code i at bits
6i..6i+5), i.e. three int64, arranged in tiles of 16 rows x 256 k:
[N/16, K/256, 3 j, 16 row, 8 block] int64 (int64 j of each block in plane j),
so a wavefront's load of one plane of a tile is a contiguous 1 KB. N is
padded to a multiple of 64 and K to 256 with zero codes; scales stay raw.

M <= 256 (128 on gfx942) runs an MFMA kernel that converts the weight tile to
bf16 in registers; larger M dequantizes the weight once and calls the platform
GEMM.
"""

import torch

from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_BLOCK_SIZE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.triton_utils import gl, gluon, tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp6LinearKernel, MxFp6LinearLayerConfig

cdna4 = gl.amd.cdna4

_N_ALIGN = 64
_K_ALIGN = 256
_MFMA_MAX_M = 256
# gfx942 (swept on MI300X): M bucket -> config for N <= 4096, <= 12288, larger.
# Larger M is faster through the dequantized weight.
_MFMA_CFG_GFX942 = {
    16: ((16, 16, 8, 1), (16, 64, 2, 2), (16, 32, 2, 2)),
    32: ((32, 16, 4, 1), (32, 64, 1, 4), (32, 128, 1, 8)),
    64: ((32, 32, 4, 2), (64, 64, 2, 4), (64, 128, 1, 8)),
    128: ((32, 64, 2, 4), (64, 64, 1, 2), (64, 256, 1, 8)),
}


@gluon.jit
def _scale(ws):
    """E8M0 byte s -> fp32 2^(s - 127)."""
    return (ws.to(gl.int32) << 23).to(gl.float32, bitcast=True)


# The pk32 conversion reads a 6-dword source tuple and writes a 16-dword
# result tuple, which inline asm operands cannot express, so both go through
# fixed (clobbered) registers. The s_nops cover the cvt_scale forwarding
# hazard, which the compiler cannot see through inline asm.
_CONS_BF16 = gl.constexpr(
    ",".join(["=v"] * 16 + ["v"] * 8 + [f"~{{v{i}}}" for i in range(22)])
)


@gluon.jit
def _cvt_bf16(w0, w1, w2, scale, FMT: gl.constexpr):
    """One block (three int64) -> 16 bf16 pairs times `scale`: output t,
    slot p is element 2t + p. Inputs are broadcast over a trailing dim of 2
    (pack=2)."""
    if tl.target_info.is_hip_cdna3():
        return _cvt_bf16_cdna3(w0, w1, w2, scale, FMT)
    if FMT == "e2m3":
        op: gl.constexpr = "v_cvt_scalef32_pk32_bf16_fp6"
    else:
        op: gl.constexpr = "v_cvt_scalef32_pk32_bf16_bf6"
    asm: gl.constexpr = (
        "v_mov_b64 v[0:1], $16\nv_mov_b64 v[2:3], $18\nv_mov_b64 v[4:5], $20\n"
        "s_nop 1\n" + op + " v[6:21], v[0:5], $22\ns_nop 1\n"
        "v_mov_b32 $0, v6\nv_mov_b32 $1, v7\nv_mov_b32 $2, v8\nv_mov_b32 $3, v9\n"
        "v_mov_b32 $4, v10\nv_mov_b32 $5, v11\nv_mov_b32 $6, v12\nv_mov_b32 $7, v13\n"
        "v_mov_b32 $8, v14\nv_mov_b32 $9, v15\nv_mov_b32 $10, v16\nv_mov_b32 $11, v17\n"
        "v_mov_b32 $12, v18\nv_mov_b32 $13, v19\nv_mov_b32 $14, v20\nv_mov_b32 $15, v21"
    )  # fmt: skip
    return gl.inline_asm_elementwise(
        asm,
        _CONS_BF16,
        [w0, w1, w2, scale],
        dtype=(gl.bfloat16,) * 16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _bits(d, R: gl.constexpr):
    """Bits R..R+31 of a block given as six uint32 (zeros below bit 0)."""
    i: gl.constexpr = max(R, 0) // 32
    sh: gl.constexpr = max(R, 0) % 32
    if R < 0:
        r = d[0] << -R
    elif sh == 0:
        r = d[i]
    elif i == 5:
        r = d[5] >> sh
    else:
        r = (d[i] >> sh) | (d[min(i + 1, 5)] << (32 - sh))
    return r


@gluon.jit
def _cvt_bf16_cdna3(w0, w1, w2, scale, FMT: gl.constexpr):
    """`_cvt_bf16` without the gfx950 pk32 conversion. With the two codes of
    pair t at bits 10..15 of each half, an arithmetic shift and mask give an
    fp16 pair (FP6 subnormals become fp16 subnormals), the fp16 multiply
    rebiases it and v_fma_mix applies the fp32 scale into slot p (the -0.0
    addend keeps -0). Truncating to bf16 is exact: at most 4 significant bits.
    """
    d = (
        w0.to(gl.uint32), (w0 >> 32).to(gl.uint32),
        w1.to(gl.uint32), (w1 >> 32).to(gl.uint32),
        w2.to(gl.uint32), (w2 >> 32).to(gl.uint32),
    )  # fmt: skip
    # `_scale` gives E8M0 0 (2^-127, an fp32 denormal) as zero and 255 (NaN)
    # as inf; fix both up as the gfx950 conversion does.
    sb = scale.to(gl.uint32, bitcast=True)
    sb = gl.where(sb == 0, 0x400000, gl.where(sb == 0x7F800000, 0x7FC00000, sb))
    sc = sb.to(gl.float32, bitcast=True)
    if FMT == "e2m3":
        sh: gl.constexpr = "3"
        mask: gl.constexpr = "0x8f808f80"
        bias: gl.constexpr = 0x74007400  # fp16 2^14 pair
    else:
        sh: gl.constexpr = "2"
        mask: gl.constexpr = "0x9f009f00"
        bias: gl.constexpr = 0x6C006C00  # fp16 2^12 pair
    layout: gl.constexpr = w0.type.layout
    consts = [
        gl.full(w0.shape, 0x80000000, gl.uint32, layout=layout),  # -0.0
        gl.full(w0.shape, bias, gl.uint32, layout=layout),
    ]
    asm: gl.constexpr = (
        "v_pk_ashrrev_i16 $1, " + sh + ", $2 op_sel_hi:[0,1]\n"
        "v_and_b32 $1, " + mask + ", $1\nv_pk_mul_f16 $1, $1, $8\n"
        "v_fma_mix_f32 $0, $1, $4, $6 op_sel_hi:[1,0,0]\n"
        "v_fma_mix_f32 $1, $1, $4, $6 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
    )  # fmt: skip
    out = ()
    for t in gl.static_range(16):
        # Code 2t at bits 10..15, code 2t + 1 at bits 26..31.
        y = (_bits(d, 12 * t - 10) & 0xFFFF) | (_bits(d, 12 * t - 20) & 0xFFFF0000)
        v = gl.inline_asm_elementwise(
            asm, "=&v,=&v" + ",v" * 8, [y, sc] + consts, gl.float32, True, 2
        )
        v = (v.to(gl.uint32, bitcast=True) >> 16).to(gl.uint16)
        out += (v.to(gl.bfloat16, bitcast=True),)
    return out


@gluon.jit
def _load_w(w_ptr, s_ptr, w_off, s_off):
    w0 = cdna4.buffer_load(w_ptr, w_off)
    w1 = cdna4.buffer_load(w_ptr, w_off + 128)
    w2 = cdna4.buffer_load(w_ptr, w_off + 256)
    ws = cdna4.buffer_load(s_ptr, s_off)
    return w0, w1, w2, ws


@gluon.jit
def _b_tile(
    w0, w1, w2, ws, KW: gl.constexpr, BN: gl.constexpr, L5: gl.constexpr,
    LB: gl.constexpr, FMT: gl.constexpr,
):  # fmt: skip
    """[KW, 2 b, 4 q, BN] blocks -> [KW, 256, BN] bf16 MFMA operand. Lane q
    holds blocks 2q, 2q + 1 (k = 64q + 32b + i) as logical k 64r + 16q + e,
    r = 2b + i // 16, e = i % 16."""
    z = gl.zeros([KW, 2, 4, BN, 2], gl.float32, layout=L5)
    sc = gl.broadcast(_scale(ws)[:, :, :, :, None], z)[0]
    a0 = gl.broadcast(w0[:, :, :, :, None], z)[0]
    a1 = gl.broadcast(w1[:, :, :, :, None], z)[0]
    a2 = gl.broadcast(w2[:, :, :, :, None], z)[0]
    o = _cvt_bf16(a0, a1, a2, sc, FMT)
    t = gl.join(
        gl.join(
            gl.join(gl.join(o[0], o[1]), gl.join(o[2], o[3])),
            gl.join(gl.join(o[4], o[5]), gl.join(o[6], o[7])),
        ),
        gl.join(
            gl.join(gl.join(o[8], o[9]), gl.join(o[10], o[11])),
            gl.join(gl.join(o[12], o[13]), gl.join(o[14], o[15])),
        ),
    )  # [KW, b, q, BN, p, t0, t1, t2, t3] with i = 2t + p
    t = gl.permute(t, (0, 1, 8, 2, 7, 6, 5, 4, 3))
    return gl.convert_layout(gl.reshape(t, [KW, 256, BN]), LB)


@gluon.jit
def _a_op(a, KW: gl.constexpr, BM: gl.constexpr, LA: gl.constexpr):
    return gl.convert_layout(gl.reshape(a, [KW, BM, 256]), LA)


@gluon.jit
def _load_mfma(w_ptr, s_ptr, x_ptr, w_off, s_off, a_off, a_k, K, EVEN_K: gl.constexpr):
    w0, w1, w2, ws = _load_w(w_ptr, s_ptr, w_off, s_off)
    if EVEN_K:
        a = cdna4.buffer_load(x_ptr, a_off)
    else:
        a = cdna4.buffer_load(x_ptr, a_off, mask=a_k < K, other=0.0)
    return w0, w1, w2, ws, a


@gluon.constexpr_function
def _mfma_layout(KW, WN):
    # CDNA3 bf16 MFMA is 16x16x16; k_width 16 keeps the operand k order.
    cdna3 = tl.target_info.is_hip_cdna3()
    return gl.amd.AMDMFMALayout(
        version=3 if cdna3 else 4,
        instr_shape=[16, 16, 16 if cdna3 else 32],
        transposed=True,
        warps_per_cta=[KW, 1, WN],
    )


@gluon.constexpr_function
def _a_layout(KW, WN):
    return gl.BlockedLayout(
        [1, 1, 1, 1, 8], [1, 2, 4, 4, 2], [KW, WN, 1, 1, 1], [4, 2, 3, 1, 0]
    )


@gluon.constexpr_function
def _a_row_layout(KW, WN):
    """Layout of `_mxfp6_tile`'s rows."""
    S34 = gl.SliceLayout(3, gl.SliceLayout(4, _a_layout(KW, WN)))
    return gl.SliceLayout(0, gl.SliceLayout(2, S34))


@gluon.jit
def _mxfp6_tile(
    x_ptr, w_ptr, s_ptr, rows, n0, K, n_it, stride_xm, stride_w, stride_s,
    FMT: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, KW: gl.constexpr,
    WN: gl.constexpr, EVEN_K: gl.constexpr,
):  # fmt: skip
    """x[rows] @ W[n0:n0 + BN]^T over n_it steps of 256 * KW k, as fp32
    [BM, BN] in SliceLayout(0, _mfma_layout(KW, WN)); rows are in
    _a_row_layout(KW, WN). x columns >= K read as zero unless EVEN_K.

    KW x WN warps: KW split K (one 256-k step each, batched MFMA over KW,
    reduced at the end), WN split the BN columns and share the A tile."""
    MF: gl.constexpr = _mfma_layout(KW, WN)
    LA: gl.constexpr = gl.DotOperandLayout(0, MF, k_width=16)
    LB: gl.constexpr = gl.DotOperandLayout(1, MF, k_width=16)
    L5: gl.constexpr = gl.BlockedLayout(
        [1, 2, 1, 1, 2], [1, 1, 4, 16, 1], [KW, 1, 1, WN, 1], [4, 1, 3, 2, 0]
    )
    LW: gl.constexpr = gl.SliceLayout(4, L5)  # [KW, 2 b, 4 q, BN]
    L_kb: gl.constexpr = gl.SliceLayout(2, gl.SliceLayout(3, LW))
    L_q: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, LW)))
    L_n: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, LW)))
    wkw = gl.arange(0, KW, layout=gl.SliceLayout(1, L_kb))[:, None, None, None]
    wb = gl.arange(0, 2, layout=gl.SliceLayout(0, L_kb))[None, :, None, None]
    wq = gl.arange(0, 4, layout=L_q)[None, None, :, None]
    wn = (n0 + gl.arange(0, BN, layout=L_n))[None, None, None, :]
    w_off = (wn // 16) * (16 * stride_w) + wkw * 384 + (wn % 16) * 8 + 2 * wq + wb
    w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 2, 1, 1]), [1, 2, 1, 1])
    s_off = wn * stride_s + wkw * 8 + 2 * wq + wb

    # A is loaded coalesced as [KW, BM, a, b, t] at k = 64b + 16a + t, which
    # is logical k 64a + 16b + t of the MFMA operand (see _b_tile);
    # convert_layout redistributes it through LDS.
    LAG: gl.constexpr = _a_layout(KW, WN)
    S4: gl.constexpr = gl.SliceLayout(4, LAG)
    S34: gl.constexpr = gl.SliceLayout(3, S4)
    S24: gl.constexpr = gl.SliceLayout(2, S4)
    St: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, LAG)))
    ab = gl.arange(0, KW, layout=gl.SliceLayout(1, gl.SliceLayout(2, S34)))
    aa = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, S34)))
    abb = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, S24)))
    at = gl.arange(0, 16, layout=gl.SliceLayout(0, St))
    a_k = (
        ab[:, None, None, None, None] * 256
        + aa[None, None, :, None, None] * 16
        + abb[None, None, None, :, None] * 64
        + at[None, None, None, None, :]
    )
    a_off = (
        ab[:, None, None, None, None] * 256
        + rows[None, :, None, None, None] * stride_xm
        + aa[None, None, :, None, None] * 16
        + abb[None, None, None, :, None] * 64
        + at[None, None, None, None, :]
    )
    a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 1, 1, 1, 8]), [1, 1, 1, 1, 8])

    acc = gl.zeros([KW, BM, BN], gl.float32, layout=MF)
    w0, w1, w2, ws, a = _load_mfma(
        w_ptr, s_ptr, x_ptr, w_off, s_off, a_off, a_k, K, EVEN_K
    )
    # Unrolled by two so the prefetched block needs no loop-carried copy
    # (a copy makes the compiler wait for the prefetch at the back edge).
    for _ in range(0, (n_it - 1) // 2):
        v0, v1, v2, vs, a1 = _load_mfma(
            w_ptr, s_ptr, x_ptr, w_off + 384 * KW, s_off + 8 * KW,
            a_off + 256 * KW, a_k + 256 * KW, K, EVEN_K,
        )  # fmt: skip
        b = _b_tile(w0, w1, w2, ws, KW, BN, L5, LB, FMT)
        acc = cdna4.mfma(_a_op(a, KW, BM, LA), b, acc)
        w_off += 768 * KW
        s_off += 16 * KW
        a_off += 512 * KW
        a_k += 512 * KW
        w0, w1, w2, ws, a = _load_mfma(
            w_ptr, s_ptr, x_ptr, w_off, s_off, a_off, a_k, K, EVEN_K
        )
        b = _b_tile(v0, v1, v2, vs, KW, BN, L5, LB, FMT)
        acc = cdna4.mfma(_a_op(a1, KW, BM, LA), b, acc)
    if (n_it - 1) % 2 == 1:
        v0, v1, v2, vs, a1 = _load_mfma(
            w_ptr, s_ptr, x_ptr, w_off + 384 * KW, s_off + 8 * KW,
            a_off + 256 * KW, a_k + 256 * KW, K, EVEN_K,
        )  # fmt: skip
        b = _b_tile(w0, w1, w2, ws, KW, BN, L5, LB, FMT)
        acc = cdna4.mfma(_a_op(a, KW, BM, LA), b, acc)
        w0, w1, w2, ws, a = v0, v1, v2, vs, a1
    b = _b_tile(w0, w1, w2, ws, KW, BN, L5, LB, FMT)
    acc = cdna4.mfma(_a_op(a, KW, BM, LA), b, acc)
    return gl.sum(acc, axis=0)


@gluon.jit
def _mxfp6_mfma_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_w,
    stride_s,
    stride_om,
    FMT: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    KW: gl.constexpr,
    WN: gl.constexpr,
    EVEN_M: gl.constexpr,
):
    LO: gl.constexpr = gl.SliceLayout(0, _mfma_layout(KW, WN))
    m0 = gl.program_id(0) * BM  # m fastest: CTAs sharing a weight tile co-run
    n0 = gl.program_id(1) * BN
    rows = m0 + gl.arange(0, BM, layout=_a_row_layout(KW, WN))
    r = _mxfp6_tile(
        x_ptr, w_ptr, s_ptr, rows if EVEN_M else gl.minimum(rows, M - 1), n0, K,
        K // (256 * KW), stride_xm, stride_w, stride_s, FMT, BM, BN, KW, WN, True,
    )  # fmt: skip
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, LO))
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, LO))
    gl.store(
        out_ptr + om[:, None] * stride_om + on[None, :],
        r.to(out_ptr.dtype.element_ty),
        mask=(om[:, None] < M) & (on[None, :] < N),
    )


@gluon.jit
def _mxfp6_dequant_kernel(
    w_ptr, s_ptr, out_ptr, N, K, stride_we, stride_w, stride_se, stride_s,
    stride_oe, stride_o, FMT: gl.constexpr,
):  # fmt: skip
    """One 16 x 256 tile of matrix program_id(2) to bf16, one block per
    thread."""
    e = gl.program_id(2).to(gl.int64)
    w_ptr += e * stride_we
    s_ptr += e * stride_se
    out_ptr += e * stride_oe
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [8, 8, 1], [2, 1, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(2, L3)  # [16 row, 8 block]
    n = gl.program_id(0) * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, LW))[:, None]
    blk = gl.arange(0, 8, layout=gl.SliceLayout(0, LW))[None, :]
    w_off = (n // 16) * (16 * stride_w) + gl.program_id(1) * 384 + (n % 16) * 8 + blk
    s_off = n * stride_s + gl.program_id(1) * 8 + blk
    w0, w1, w2, ws = _load_w(w_ptr, s_ptr, w_off, s_off)
    z = gl.zeros([16, 8, 2], gl.float32, layout=L3)
    o = _cvt_bf16(
        gl.broadcast(w0[:, :, None], z)[0],
        gl.broadcast(w1[:, :, None], z)[0],
        gl.broadcast(w2[:, :, None], z)[0],
        gl.broadcast(_scale(ws)[:, :, None], z)[0],
        FMT,
    )
    t = gl.join(
        gl.join(
            gl.join(gl.join(o[0], o[1]), gl.join(o[2], o[3])),
            gl.join(gl.join(o[4], o[5]), gl.join(o[6], o[7])),
        ),
        gl.join(
            gl.join(gl.join(o[8], o[9]), gl.join(o[10], o[11])),
            gl.join(gl.join(o[12], o[13]), gl.join(o[14], o[15])),
        ),
    )  # [row, block, p, t0, t1, t2, t3] with i = 2t + p
    LS: gl.constexpr = gl.BlockedLayout([1, 8], [2, 32], [2, 1], [1, 0])
    t = gl.reshape(gl.permute(t, (0, 1, 6, 5, 4, 3, 2)), [16, 256])
    t = gl.convert_layout(t, LS)
    rn = gl.program_id(0) * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, LS))
    rk = gl.program_id(1) * 256 + gl.arange(0, 256, layout=gl.SliceLayout(0, LS))
    mask = (rn[:, None] < N) & (rk[None, :] < K)
    gl.store(out_ptr + rn[:, None] * stride_o + rk[None, :], t, mask=mask)


def _mfma_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    """(BM, BN, KW, WN): KW x WN warps split K x BN. Swept on MI350X; see
    `_MFMA_CFG_GFX942` for gfx942."""
    if not current_platform.supports_mx():  # gfx942
        bucket = next(m for m in _MFMA_CFG_GFX942 if m >= M)
        cfg = _MFMA_CFG_GFX942[bucket][(N > 4096) + (N > 12288)]
    elif M > 64:
        if N <= 4096:
            cfg = (32, 64, 2, 4) if M <= 128 else (32, 64, 1, 4)
        else:
            cfg = (32, 64, 1, 4) if M <= 128 else (64, 64, 1, 4)
    elif N <= 4096:
        deep = K >= 8192
        if M <= 16:
            cfg = (16, 16, 8 if (8 if deep else 4) >= M else 4, 1)
        elif M <= 32:
            cfg = (16, 32, 4, 1) if deep else (16, 32, 2, 2)
        else:
            cfg = (16, 64, 2, 4)
    elif N >= 16384:
        if M <= 16:
            cfg = (16, 128, 1, 4) if M <= 8 else (16, 32, 1, 2)
        else:
            cfg = (32, 128, 1, 8) if M <= 32 else (32, 128, 1, 2)
    elif M <= 32:
        cfg = (16, 64, 2, 4) if M <= 16 else (32, 64, 2, 4)
    else:
        cfg = (32, 32, 1, 1)
    bm, bn, kw, wn = cfg
    while (K // 256) % kw:
        kw //= 2
    return bm, bn, kw, wn


def _dequant(
    w: torch.Tensor, s: torch.Tensor, n: int, k: int, fmt: str
) -> torch.Tensor:
    """Tiles [..., N', 3K'/32] and scales [..., N', K'/32], with at most one
    leading (expert) dim, to bf16 [..., n, k]."""
    w3, s3 = (w, s) if w.dim() == 3 else (w[None], s[None])
    out = torch.empty((w3.shape[0], n, k), dtype=torch.bfloat16, device=w.device)
    grid = (triton.cdiv(n, 16), triton.cdiv(k, 256), w3.shape[0])
    _mxfp6_dequant_kernel[grid](
        w3, s3, out, n, k, *w3.stride()[:2], *s3.stride()[:2], *out.stride()[:2],
        FMT=fmt, num_warps=2,
    )  # fmt: skip
    return out.view(*w.shape[:-2], n, k)


def _rocm_mxfp6_w6a16_linear_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    n: int,
    fmt: str,
) -> torch.Tensor:
    dtype = x.dtype
    x = x.to(torch.bfloat16)
    M, K = x.shape
    max_m = _MFMA_MAX_M if current_platform.supports_mx() else max(_MFMA_CFG_GFX942)
    if max_m < M:
        return torch.nn.functional.linear(x, _dequant(w, w_scale, n, K, fmt)).to(dtype)
    k_pad = w.shape[1] * 32 // 3
    x = torch.nn.functional.pad(x, (0, k_pad - K)) if k_pad != K else x.contiguous()
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    args = (x, w, w_scale, out, M, n, k_pad, x.stride(0), w.stride(0))
    args += (w_scale.stride(0), out.stride(0))
    bm, bn, kw, wn = _mfma_cfg(M, n, k_pad)
    grid = (triton.cdiv(M, bm), triton.cdiv(n, bn))
    _mxfp6_mfma_kernel[grid](
        *args,
        FMT=fmt,
        BM=bm,
        BN=bn,
        KW=kw,
        WN=wn,
        EVEN_M=M % bm == 0,
        num_warps=kw * wn,
    )
    return out.to(dtype)


def _rocm_mxfp6_w6a16_linear_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    n: int,
    fmt: str,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], n))


# Opaque: the path and tile choice branch on the token count, which a compiled
# caller must not freeze at its trace-time value.
direct_register_custom_op(
    op_name="rocm_mxfp6_w6a16_linear",
    op_func=_rocm_mxfp6_w6a16_linear_impl,
    fake_impl=_rocm_mxfp6_w6a16_linear_fake,
)


def repack_mxfp6_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed checkpoint FP6 weight -> the kernels' tiles (module docstring).

    Args:
        weight: [..., N, 3K/4] uint8, four FP6 codes per three bytes, code j
            of a group at bits 6j..6j+5 of the little-endian 24-bit word.
        weight_scale: [..., N, K/32] E8M0 (uint8).

    Returns:
        Tiled int64 [..., N', 3K'/32] and scales uint8 [..., N', K'/32]; N'
        and K' are N and K padded to multiples of 64 and 256 with zero codes.

    """
    *lead, N, K = weight.shape
    K = K * 4 // 3
    Np, Kp = round_up(N, _N_ALIGN), round_up(K, _K_ALIGN)
    b = weight.view(torch.uint8).reshape(*lead, N, K // 32, 24)
    b = torch.nn.functional.pad(b, (0, 0, 0, Kp // 32 - K // 32, 0, Np - N))
    # [n16, row, step, block, j] -> [n16, step, j, row, block]
    w = b.contiguous().view(torch.int64).view(*lead, Np // 16, 16, Kp // 256, 8, 3)
    d = len(lead)
    w = w.permute(*range(d), d, d + 2, d + 4, d + 1, d + 3).contiguous()
    scale = torch.nn.functional.pad(
        weight_scale.view(torch.uint8), (0, Kp // 32 - K // 32, 0, Np - N)
    )
    return w.view(*lead, Np, Kp * 3 // 32), scale.contiguous()


class RocmMxfp6LinearKernel(MxFp6LinearKernel):
    """MXFP6 weight-only (W6A16) linear for gfx942 and gfx950."""

    def __init__(self, config: MxFp6LinearLayerConfig) -> None:
        super().__init__(config)
        self.fmt = "e2m3" if config.weight_quant_key == kMxfp6E2M3Static else "e3m2"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "not ROCm"
        from vllm.platforms.rocm import on_gfx942

        if not (current_platform.supports_mx() or on_gfx942()):
            return False, "native MXFP6 requires gfx942 or gfx95x"
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        if config.weight_quant_key not in (kMxfp6E2M3Static, kMxfp6E3M2Static):
            return False, "only supports MXFP6 weights"
        if config.activation_quant_key is not None:
            return False, "only supports unquantized (16-bit) activations"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        N = layer.weight.shape[0]
        K = layer.weight.shape[1] * 4 // 3
        weight_scale = layer.weight_scale.data[:N, : K // OCP_MX_BLOCK_SIZE]
        w, scale = repack_mxfp6_weight(layer.weight.data, weight_scale)
        replace_parameter(layer, "weight", w)
        replace_parameter(layer, "weight_scale", scale)
        layer.mxfp6_out_features = N

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.ops.vllm.rocm_mxfp6_w6a16_linear(
            x.reshape(-1, x.shape[-1]),
            layer.weight,
            layer.weight_scale,
            layer.mxfp6_out_features,
            self.fmt,
        )
        out = out.reshape(*x.shape[:-1], out.shape[-1])
        if bias is not None:
            out = out + bias
        return out
