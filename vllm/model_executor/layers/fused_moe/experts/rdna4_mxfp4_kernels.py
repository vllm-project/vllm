# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1201 MXFP4 expert kernels for GPT-OSS-20B."""

import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.utils import refill_derived
from vllm.triton_utils import gl, gluon, tl, triton
from vllm.utils.platform_utils import num_compute_units


def prepare_rdna4_scales(
    layer: torch.nn.Module, cfg: FusedMoEConfig, quant: FusedMoEQuantConfig
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Prepare K-major E8M0 scales before capture, only for padded GPT-OSS-20B."""
    from triton_kernels.tensor import Tensor
    from triton_kernels.tensor_details.layout import StridedLayout

    if (
        envs.VLLM_BATCH_INVARIANT
        or cfg.tp_size != 1
        or cfg.ep_size != 1
        or cfg.num_experts != 32
        or cfg.num_local_experts != 32
        or cfg.experts_per_token != 4
        or cfg.in_dtype != torch.bfloat16
        or cfg.activation != MoEActivation.SWIGLUOAI
        or cfg.hidden_dim_unpadded != 2880
        or cfg.intermediate_size_per_partition_unpadded != 2880
        or cfg.hidden_dim != 3072
        or cfg.intermediate_size_per_partition != 3072
    ):
        return None

    scales = []
    for name, precision, bias, width in (
        ("w13", quant.w1_precision, quant.w1_bias, 5760),
        ("w2", quant.w2_precision, quant.w2_bias, 2880),
    ):
        w = getattr(layer, f"{name}_weight_triton", None)
        if (
            not isinstance(w, Tensor)
            or not isinstance(w.storage.layout, StridedLayout)
            or precision is None
            or precision.b_microblock_size != 32
            or not isinstance(precision.b_mx_scale, Tensor)
            or not isinstance(precision.b_mx_scale.storage.layout, StridedLayout)
            or precision.a_mx_scale is not None
            or precision.c_mx_scale is not None
            or bias is None
        ):
            return None
        codes = w.storage.data
        scale = precision.b_mx_scale.storage.data
        n = 6144 if name == "w13" else 3072
        if (
            codes.shape != (32, 1536, n)
            or codes.dtype != torch.uint8
            or not codes.transpose(1, 2).is_contiguous()
            or codes.data_ptr() % 4
            or scale.shape != (32, 96, n)
            or scale.dtype != torch.uint8
            or bias.dtype != torch.float32
            or bias.shape != (32, n)
            or bias.stride(1) != 1
        ):
            return None
        # The Gluon LUT is exact only for these exponents. Check once at load
        # time, not on a decode step, and never skip nonzero weight padding.
        lo, hi = torch.aminmax(scale[:, :90, :width])
        invalid = (
            (lo < 2)
            | (hi > 252)
            | codes[:, 1440:, :].any()
            | codes[:, :, width:].any()
            | bias[:, width:].any()
        )
        if invalid.item():
            return None
        scales.append(scale.transpose(1, 2).contiguous())
    return (
        refill_derived(layer, "_rdna_w13_scale", scales[0]).transpose(1, 2),
        refill_derived(layer, "_rdna_w2_scale", scales[1]).transpose(1, 2),
    )


def rdna4_mxfp4_moe(x, w1, w2, scales, b1, b2, routing, inverse):
    """Use the existing expert order and its inverse for the two projections."""
    from .gpt_oss_triton_kernels_moe import masked_moe_sum

    m = x.shape[0]
    rows = m * 4
    out = torch.empty_like(x)
    w1, w2 = w1.storage.data, w2.storage.data
    s1, s2 = scales
    sizes, offsets = routing.ragged.slice_sizes, routing.ragged.slice_offs
    order, gate = routing.scatter_indx, routing.gate_scal
    inter = x.new_empty((rows, 2880))
    if m <= 32:
        # Each projection has eleven full K tiles plus a 64-element tail.
        tiles1, tiles2 = 5760 // 64, 2880 // 64
        split = 2
        part = torch.empty((split, rows, 2880), device=x.device, dtype=torch.float32)
        ctrl = torch.zeros(2 + 32 + tiles2, device=x.device, dtype=torch.int32)
        # The kernel resets `ctrl` back to zero on the last exiting CTA so that
        # CUDA/HIP graph replay (which reuses the same `ctrl` buffer without
        # re-running host zero-init) always starts from clean counters.
        grid = min(
            min(rows, 32) * (tiles1 + split * tiles2),
            num_compute_units(x.get_device()) * 5,
        )
        _decode_moe_fused_kernel[(grid,)](
            x,
            x.stride(0),
            w1,
            w1.stride(0),
            w1.stride(2),
            s1,
            s1.stride(0),
            s1.stride(2),
            b1,
            b1.stride(0),
            w2,
            w2.stride(0),
            w2.stride(2),
            s2,
            s2.stride(0),
            s2.stride(2),
            b2,
            b2.stride(0),
            inter,
            inter.stride(0),
            part,
            part.stride(0),
            part.stride(1),
            sizes,
            offsets,
            order,
            gate,
            inverse,
            ctrl,
            out,
            out.stride(0),
            m,
            2880,
            3072,
            1.702,
            7.0,
            tiles1,
            11,
            1,
            tiles2,
            11,
            6,
            1,
            32,
            BN1=64,
            BK1=256,
            BN2=64,
            BK2=256,
            SPLIT_K=split,
            BT=16,
            HAS_B1=True,
            HAS_B2=True,
            PAD_BLOCK=64,
            E_PAD=32,
            TOPK=4,
            BM=16 if m <= 16 else 32,
            BK_TAIL=64,
            num_warps=4,
            num_stages=1,
        )
        return out

    scratch = x.new_empty((rows, 3072))
    grid_m = triton.cdiv(rows, 128) + 32
    for src, w, scale, bias, dst, first in (
        (x, w1, s1, b1, inter, True),
        (inter, w2, s2, b2, scratch, False),
    ):
        grid_n = (5760 if first else 3072) // 128
        _pfg_mx_matmul[(grid_m * grid_n,)](
            src,
            src.stride(0),
            order if first else None,
            w,
            w.stride(0) // 4,
            w.stride(2) // 4,
            scale,
            scale.stride(0),
            scale.stride(2),
            bias,
            bias.stride(0),
            dst,
            dst.stride(0),
            None if first else gate,
            None if first else order,
            sizes,
            offsets,
            grid_m,
            grid_n,
            5760 if first else 2880,
            dst.shape[1],
            2880,
            1.702,
            7.0,
            SWIGLU=first,
            TOPK=4,
            N_EXPTS=32,
            BN=128,
            NW=4,
            EXPERT_MAJOR=not first,
            num_warps=4,
        )
    masked_moe_sum(scratch.view(m, 4, 3072), None, out)
    return out


@gluon.jit
def _pfg_add(a, b):
    return a + b


@gluon.constexpr_function
def _pfg_layouts(BN, NW):
    # warp w owns the 16-column WMMA blocks w, w + NW, ... of the BN-wide tile
    nwarp_b = NW.bit_length() - 1
    nrep = [[0, 16 * NW << i] for i in range((BN // (16 * NW)).bit_length() - 1)]
    lanes_n = [[0, 1], [0, 2], [0, 4], [0, 8]]
    warps = [[0, 16 << i] for i in range(nwarp_b)]
    wmma = gl.amd.AMDWMMALayout(
        2, True, [[0, 1 << i] for i in range(nwarp_b)], [], [16, 16, 16]
    )
    # codes of one 64-K step, [8 words, BN]: word = 4 * chunk + 2 * j + half
    # (j: WMMA K block inside the 32-K chunk; half: lane bit 4)
    lw = gl.DistributedLinearLayout(
        [[2, 0], [4, 0]] + nrep, lanes_n + [[1, 0]], warps, [], [8, BN]
    )
    # scales of one 64-K step, [2 chunks, BN]
    ls = gl.DistributedLinearLayout(
        [[1, 0]] + nrep, lanes_n + [[0, 0]], warps, [], [2, BN]
    )
    # one 32-K chunk in WMMA B-operand order, [4 words, BN]: word' = half + 2 * j
    l32 = gl.DistributedLinearLayout(
        [[2, 0]] + nrep, lanes_n + [[1, 0]], warps, [], [4, BN]
    )
    return wmma, lw, ls, l32


@gluon.jit
def _pfg_lds_barrier(NW: gl.constexpr):
    # Wait for LDS only, leaving prefetched global loads in flight.
    t = gl.arange(0, 32 * NW, layout=gl.BlockedLayout([1], [32], [NW], [0]))
    gl.inline_asm_elementwise(
        "s_wait_dscnt 0x0\n s_barrier_signal -1\n s_barrier_wait -1",
        "=v,v",
        [t],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _pfg_deq(wq, sq):
    # Eight E2M1 codes per word, low nibble first. Each output packs a BF16 pair.
    x = sq.to(gl.int32) - 1
    h = x >> 1
    p = x & 1
    # High-byte LUT for magnitudes 0..3 and 4..7, with the scale folded in.
    th1 = gl.expand_dims((h * 0x010101 + p * 0x010100) << 8, 0)
    th0 = gl.expand_dims((h * 0x010101 + p * 0x010100) * 256 + h + 0x01010101, 0)
    # low-byte LUT ((exp & 1) << 7 | mantissa << 6); depends only on the parity of s
    ev = p == 0
    tl1 = gl.expand_dims(
        gl.where(ev, -1065353216, 1073774592), 0
    )  # 0xC0800000 / 0x40008000
    tl0 = gl.expand_dims(
        gl.where(ev, -1065336832, 1073791104), 0
    )  # 0xC0804000 / 0x4000C080
    th1, _ = gl.broadcast(th1, wq)
    th0, _ = gl.broadcast(th0, wq)
    tl1, _ = gl.broadcast(tl1, wq)
    tl0, _ = gl.broadcast(tl0, wq)
    o0, o1, o2, o3, t0, t1, t2, t3, t4, t5 = gl.inline_asm_elementwise(
        """
        v_and_b32 $4, 0x07070707, $10
        v_lshrrev_b32 $5, 4, $10
        v_and_b32 $5, 0x07070707, $5
        v_perm_b32 $6, $12, $11, $4
        v_perm_b32 $7, $14, $13, $4
        v_perm_b32 $8, $12, $11, $5
        v_perm_b32 $9, $14, $13, $5
        v_lshlrev_b32 $4, 4, $10
        v_and_or_b32 $6, $4, 0x80808080, $6
        v_and_or_b32 $8, $10, 0x80808080, $8
        v_perm_b32 $4, $6, $7, 0x05010400
        v_perm_b32 $5, $6, $7, 0x07030602
        v_perm_b32 $6, $8, $9, 0x05010400
        v_perm_b32 $7, $8, $9, 0x07030602
        v_perm_b32 $0, $6, $4, 0x05040100
        v_perm_b32 $1, $6, $4, 0x07060302
        v_perm_b32 $2, $7, $5, 0x05040100
        v_perm_b32 $3, $7, $5, 0x07060302
        """,
        "=v,=v,=v,=v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v",
        [wq, th1, th0, tl1, tl0],
        dtype=(
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
            gl.int32,
        ),
        is_pure=True,
        pack=1,
    )
    return o0, o1, o2, o3


@gluon.jit
def _pfg_split(wl, sl, BN: gl.constexpr, L32: gl.constexpr):
    # Split eight words and two scales into two K chunks of four words each.
    # in L32 order (word' = h + 2j) and per-chunk scales [BN]; register relabeling only
    w = gl.reshape(wl, [2, 4, BN])  # [c, (j, h), n]
    w = gl.permute(w, [1, 2, 0])  # [(j, h), n, c]
    w0, w1 = gl.split(w)
    s0, s1 = gl.split(gl.permute(sl, [1, 0]))
    SL: gl.constexpr = gl.SliceLayout(0, L32)
    return (
        gl.convert_layout(w0, L32, assert_trivial=True),
        gl.convert_layout(w1, L32, assert_trivial=True),
        gl.convert_layout(s0, SL, assert_trivial=True),
        gl.convert_layout(s1, SL, assert_trivial=True),
    )


@gluon.jit
def _pfg_chunk(
    acc,
    acc2,
    x_smem,
    x_smem2,
    K0: gl.constexpr,
    wq,
    sq,
    BN: gl.constexpr,
    DA: gl.constexpr,
    DB: gl.constexpr,
    BM2: gl.constexpr,
):
    # Dequantize each K chunk into WMMA registers once for both row blocks.
    o0, o1, o2, o3 = _pfg_deq(wq, sq)
    v = gl.reshape(gl.join(gl.join(o0, o2), gl.join(o1, o3)), [4, BN, 4])
    w = gl.join((v & 0xFFFF).to(gl.int16), (v >> 16).to(gl.int16))  # [4, BN, 4, 2]
    w = gl.reshape(gl.permute(w, [0, 2, 3, 1]), [32, BN]).to(gl.bfloat16, bitcast=True)
    b = gl.convert_layout(w, DB, assert_trivial=True)
    a = x_smem.slice(K0, 32, 1).load(DA)
    acc = gl.amd.rdna4.wmma(a, b, acc)
    if BM2 > 0:
        a2 = x_smem2.slice(K0, 32, 1).load(DA)
        acc2 = gl.amd.rdna4.wmma(a2, b, acc2)
    return acc, acc2


@gluon.jit
def _pfg_epilogue(
    acc,
    Bias,
    stride_be,
    Y,
    stride_ym,
    Gammas,
    WriteBack,
    expt,
    start_m,
    e_m,
    m0,
    pid_n,
    off_n,
    N_TOTAL,
    alpha,
    limit,
    SWIGLU: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    OUT_BN: gl.constexpr,
):
    bias = gl.load(
        Bias
        + expt * stride_be
        + off_n
        + gl.arange(0, BN, layout=gl.SliceLayout(0, acc.type.layout))
    )
    acc = acc + bias[None, :]
    if SWIGLU:
        gelu, lin = gl.split(gl.reshape(acc, [BM, BN // 2, 2]))
        gelu = gl.minimum(gelu, limit)
        lin = gl.minimum(gl.maximum(lin, -limit), limit)
        sg = gelu / (1 + gl.exp(-alpha * gelu))
        out = gl.fma(sg, lin, sg)
    else:
        out = acc
    OL: gl.constexpr = out.type.layout
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, OL))
    omask = om < e_m
    orows = start_m + gl.where(omask, om, 0)
    if WriteBack is not None:
        dst = gl.load(WriteBack + orows)
        omask = omask & (dst != -1)
    else:
        dst = orows
    if Gammas is not None:
        g = gl.load(Gammas + orows).to(gl.float32)
        out = out * g[:, None]
    on = pid_n * OUT_BN + gl.arange(0, OUT_BN, layout=gl.SliceLayout(0, OL))
    gl.store(
        Y + dst.to(gl.int64)[:, None] * stride_ym + on[None, :],
        out.to(Y.dtype.element_ty),
        mask=omask[:, None] & (on < N_TOTAL)[None, :],
    )


@gluon.jit
def _pfg_zero(
    Y,
    stride_ym,
    WriteBack,
    start_m,
    e_m,
    m0,
    pid_n,
    N_TOTAL,
    BM: gl.constexpr,
    OUT_BN: gl.constexpr,
    NW: gl.constexpr,
):
    ZL: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [NW, 1], [1, 0])
    zm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, ZL))
    zmask = zm < e_m
    zrows = start_m + gl.where(zmask, zm, 0)
    if WriteBack is not None:
        zdst = gl.load(WriteBack + zrows)
        zmask = zmask & (zdst != -1)
    else:
        zdst = zrows
    zn = pid_n * OUT_BN + gl.arange(0, OUT_BN, layout=gl.SliceLayout(0, ZL))
    gl.store(
        Y + zdst.to(gl.int64)[:, None] * stride_ym + zn[None, :],
        gl.zeros((BM, OUT_BN), Y.dtype.element_ty, ZL),
        mask=zmask[:, None] & (zn < N_TOTAL)[None, :],
    )


@gluon.jit
def _pfg_xoffs(
    GatherSrc,
    stride_xm,
    start_m,
    e_m,
    m0,
    TOPK: gl.constexpr,
    BM: gl.constexpr,
    XL: gl.constexpr,
):
    xm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, XL))
    xrows = start_m + gl.where(xm < e_m, xm, 0)
    xrow = gl.load(GatherSrc + xrows) // TOPK if GatherSrc is not None else xrows
    return (
        xrow[:, None] * stride_xm
        + gl.arange(0, 64, layout=gl.SliceLayout(0, XL))[None, :]
    )


@gluon.jit
def _pfg_tile(
    X,
    stride_xm,
    GatherSrc,
    W,
    stride_we,
    stride_wn,
    S,
    stride_se,
    stride_sn,
    Bias,
    stride_be,
    Y,
    stride_ym,
    Gammas,
    WriteBack,
    expt,
    start_m,
    e_m,
    m0,
    pid_n,
    N_VALID,
    N_TOTAL,
    K_VALID,
    alpha,
    limit,
    SWIGLU: gl.constexpr,
    TOPK: gl.constexpr,
    BM: gl.constexpr,
    BM2: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
):
    # rows m0 .. m0 + BM - 1 (acc) and m0 + BM .. m0 + BM + BM2 - 1 (acc2, if BM2 > 0)
    # share every dequantized B chunk. stride_we / stride_wn are in int32 words;
    # K step is 64 (K_VALID % 64 == 0)
    LAY: gl.constexpr = _pfg_layouts(BN, NW)
    WMMA: gl.constexpr = LAY[0]
    LW: gl.constexpr = LAY[1]
    LS: gl.constexpr = LAY[2]
    L32: gl.constexpr = LAY[3]
    DA: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DB: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    XL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    SM: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
    if BM2 > 0:
        BMB: gl.constexpr = BM2
    else:
        BMB: gl.constexpr = 16

    off_n = pid_n * BN
    if SWIGLU:
        OUT_BN: gl.constexpr = BN // 2
    else:
        OUT_BN: gl.constexpr = BN
    if off_n >= N_VALID:
        # zero-padded weight columns: result is exactly 0 (codes, scales, bias are 0)
        if not SWIGLU:
            _pfg_zero(
                Y,
                stride_ym,
                WriteBack,
                start_m,
                e_m,
                m0,
                pid_n,
                N_TOTAL,
                BM,
                OUT_BN,
                NW,
            )
            if BM2 > 0:
                _pfg_zero(
                    Y,
                    stride_ym,
                    WriteBack,
                    start_m,
                    e_m,
                    m0 + BM,
                    pid_n,
                    N_TOTAL,
                    BM2,
                    OUT_BN,
                    NW,
                )
    else:
        x_offs = _pfg_xoffs(GatherSrc, stride_xm, start_m, e_m, m0, TOPK, BM, XL)
        x_offs2 = _pfg_xoffs(GatherSrc, stride_xm, start_m, e_m, m0 + BM, TOPK, BMB, XL)
        wn = gl.arange(0, BN, layout=gl.SliceLayout(0, LW))
        w_offs = (
            wn[None, :] * stride_wn
            + gl.arange(0, 8, layout=gl.SliceLayout(1, LW))[:, None]
        )
        sn = gl.arange(0, BN, layout=gl.SliceLayout(0, LS))
        s_offs = (
            sn[None, :] * stride_sn
            + gl.arange(0, 2, layout=gl.SliceLayout(1, LS))[:, None]
        )
        Wb = (
            W.to(gl.pointer_type(gl.int32))
            + expt.to(gl.int64) * stride_we
            + off_n * stride_wn
        )
        Sb = S + expt.to(gl.int64) * stride_se + off_n * stride_sn
        Xb = X
        NSTEP = K_VALID // 64

        x_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], SM)
        x_smem2 = gl.allocate_shared_memory(gl.bfloat16, [BMB, 64], SM)
        acc = gl.zeros((BM, BN), gl.float32, WMMA)
        acc2 = gl.zeros((BMB, BN), gl.float32, WMMA)
        x = gl.amd.cdna3.buffer_load(Xb, x_offs)
        if BM2 > 0:
            x2 = gl.amd.cdna3.buffer_load(Xb, x_offs2)
        wl = gl.amd.cdna3.buffer_load(Wb, w_offs)
        sl = gl.amd.cdna3.buffer_load(Sb, s_offs)
        x_smem.store(x)
        if BM2 > 0:
            x_smem2.store(x2)
        _pfg_lds_barrier(NW)
        # codes/scales of step j+1 in flight while step j computes; the activations of
        # step j+1 are fetched during the second chunk of step j
        for j in range(1, NSTEP):
            Xb += 64
            nwl = gl.amd.cdna3.buffer_load(Wb + j * 8, w_offs)
            nsl = gl.amd.cdna3.buffer_load(Sb + j * 2, s_offs)
            w0, w1, s0, s1 = _pfg_split(wl, sl, BN, L32)
            acc, acc2 = _pfg_chunk(
                acc, acc2, x_smem, x_smem2, 0, w0, s0, BN, DA, DB, BM2
            )
            x = gl.amd.cdna3.buffer_load(Xb, x_offs)
            if BM2 > 0:
                x2 = gl.amd.cdna3.buffer_load(Xb, x_offs2)
            acc, acc2 = _pfg_chunk(
                acc, acc2, x_smem, x_smem2, 32, w1, s1, BN, DA, DB, BM2
            )
            _pfg_lds_barrier(NW)
            x_smem.store(x)
            if BM2 > 0:
                x_smem2.store(x2)
            _pfg_lds_barrier(NW)
            wl = nwl
            sl = nsl
        w0, w1, s0, s1 = _pfg_split(wl, sl, BN, L32)
        acc, acc2 = _pfg_chunk(acc, acc2, x_smem, x_smem2, 0, w0, s0, BN, DA, DB, BM2)
        acc, acc2 = _pfg_chunk(acc, acc2, x_smem, x_smem2, 32, w1, s1, BN, DA, DB, BM2)

        _pfg_epilogue(
            acc,
            Bias,
            stride_be,
            Y,
            stride_ym,
            Gammas,
            WriteBack,
            expt,
            start_m,
            e_m,
            m0,
            pid_n,
            off_n,
            N_TOTAL,
            alpha,
            limit,
            SWIGLU,
            BM,
            BN,
            OUT_BN,
        )
        if BM2 > 0:
            _pfg_epilogue(
                acc2,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0 + BM,
                pid_n,
                off_n,
                N_TOTAL,
                alpha,
                limit,
                SWIGLU,
                BM2,
                BN,
                OUT_BN,
            )


@gluon.jit
def _pfg_mx_matmul(
    X,
    stride_xm,
    GatherSrc,
    W,
    stride_we,
    stride_wn,
    S,
    stride_se,
    stride_sn,
    Bias,
    stride_be,
    Y,
    stride_ym,
    Gammas,
    WriteBack,
    SliceSizes,
    SliceOffs,
    grid_m,
    grid_n,
    N_VALID,
    N_TOTAL,
    K_VALID,
    alpha,
    limit,
    SWIGLU: gl.constexpr,
    TOPK: gl.constexpr,
    N_EXPTS: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
    EXPERT_MAJOR: gl.constexpr,
):
    # Each expert gets ceil(h / 128) tiles. Shrink the last tile to fit the
    # remaining rows without reading the expert histogram on the host.
    EL: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    pid = gl.program_id(0)
    offs_e = gl.arange(0, N_EXPTS, layout=EL)
    h = gl.load(SliceSizes + offs_e)
    n_tiles = (h + 127) // 128
    cum = gl.associative_scan(n_tiles, 0, _pfg_add)
    if EXPERT_MAJOR:
        # Keep one expert's activations in L2 across N tiles.
        cumg = cum * grid_n
        valid = pid < gl.max(cumg, 0)
        expt = gl.sum((cumg <= pid).to(gl.int32), 0)
        first = gl.sum(gl.where(offs_e < expt, n_tiles, 0), 0)
        nt = gl.maximum(gl.sum(gl.where(offs_e == expt, n_tiles, 0), 0), 1)
        local = pid - first * grid_n
        pid_n = local // nt
        m0 = (local % nt) * 128
    else:
        # every tile of N-tile 0, then N-tile 1, ... (an expert's tiles share the weight
        # slab of their N-tile while it is in L2)
        pid_m = pid % grid_m
        pid_n = pid // grid_m
        valid = pid_m < gl.max(cum, 0)
        expt = gl.sum((cum <= pid_m).to(gl.int32), 0)
        first = gl.sum(gl.where(offs_e < expt, n_tiles, 0), 0)
        m0 = (pid_m - first) * 128
    if valid:
        e_m = gl.load(SliceSizes + expt)
        start_m = gl.load(SliceOffs + expt)
        rem = e_m - m0
        if rem > 96:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                128,
                0,
                BN,
                NW,
            )
        elif rem > 80:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                64,
                32,
                BN,
                NW,
            )
        elif rem > 64:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                64,
                16,
                BN,
                NW,
            )
        elif rem > 48:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                64,
                0,
                BN,
                NW,
            )
        elif rem > 32:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                32,
                16,
                BN,
                NW,
            )
        elif rem > 16:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                32,
                0,
                BN,
                NW,
            )
        else:
            _pfg_tile(
                X,
                stride_xm,
                GatherSrc,
                W,
                stride_we,
                stride_wn,
                S,
                stride_se,
                stride_sn,
                Bias,
                stride_be,
                Y,
                stride_ym,
                Gammas,
                WriteBack,
                expt,
                start_m,
                e_m,
                m0,
                pid_n,
                N_VALID,
                N_TOTAL,
                K_VALID,
                alpha,
                limit,
                SWIGLU,
                TOPK,
                16,
                0,
                BN,
                NW,
            )


@triton.jit
def _decode_mx_k_loop(X, W, S, mask_r, acc, k0, n_iters, BK: tl.constexpr):
    # acc += X[:, k0:k0+n_iters*BK] @ dequant(W, S); X/W/S are row/col base
    # pointers ([BM,1] activations, [1,BN] K-contiguous codes, [BN,1] scales)
    offs_k = k0 + tl.arange(0, BK)
    offs_kw = k0 // 2 + tl.arange(0, BK // 2)
    offs_ks = k0 // 32 + tl.arange(0, BK // 32)
    XPtrs = X + offs_k[None, :]
    WPtrs = W + offs_kw[:, None]
    SPtrs = S + offs_ks[None, :]
    # scales are prefetched one K step ahead: their load is otherwise issued
    # only after the code tile's LDS round trip (a second serialized latency)
    s = tl.load(SPtrs, mask=n_iters > 0, other=0)
    for i in range(n_iters):
        SPtrs += BK // 32
        s_n = tl.load(SPtrs, mask=i + 1 < n_iters, other=0)
        x = tl.load(XPtrs, mask=mask_r[:, None], other=0.0)
        w = tl.load(WPtrs, cache_modifier=".cs")
        acc = tl.dot_scaled(x, None, "bf16", w, s, "e2m1", acc=acc, fast_math=True)
        s = s_n
        XPtrs += BK
        WPtrs += BK // 2
    return acc


@triton.jit
def _decode_mx_k_tail(
    X, W, S, mask_r, acc, k0, n_tail, BK: tl.constexpr, BK_TAIL: tl.constexpr
):
    # one masked BK step over K = [k0, k0 + n_tail * BK_TAIL), n_tail * BK_TAIL < BK
    k_rem = n_tail * BK_TAIL
    offs_k = tl.arange(0, BK)
    offs_kw = tl.arange(0, BK // 2)
    offs_ks = tl.arange(0, BK // 32)
    x = tl.load(
        X + k0 + offs_k[None, :],
        mask=mask_r[:, None] & (offs_k[None, :] < k_rem),
        other=0.0,
    )
    w = tl.load(
        W + k0 // 2 + offs_kw[:, None], mask=offs_kw[:, None] < k_rem // 2, other=0
    )
    s = tl.load(
        S + k0 // 32 + offs_ks[None, :], mask=offs_ks[None, :] < k_rem // 32, other=0
    )
    return tl.dot_scaled(x, None, "bf16", w, s, "e2m1", acc=acc, fast_math=True)


@triton.jit
def _decode_mx_tail_load(X, W, S, mask_r, k0, ok, BKT: tl.constexpr):
    # first BKT-wide K step of the remainder, issued before the main K loop so
    # its latency hides behind it (all-masked when ok is false: no traffic)
    offs_k = k0 + tl.arange(0, BKT)
    offs_kw = k0 // 2 + tl.arange(0, BKT // 2)
    offs_ks = k0 // 32 + tl.arange(0, BKT // 32)
    x = tl.load(X + offs_k[None, :], mask=mask_r[:, None] & ok, other=0.0)
    w = tl.load(W + offs_kw[:, None], mask=ok, other=0, cache_modifier=".cs")
    s = tl.load(S + offs_ks[None, :], mask=ok, other=0)
    return x, w, s


@triton.jit
def _decode_w1_item(
    X,
    stride_xm,
    W,
    stride_we,
    stride_wn,
    S,
    stride_se,
    stride_sn,
    B,
    stride_be,
    Inter,
    stride_im,
    GatherSrc,
    expt,
    cnt,
    start,
    tile,
    alpha,
    limit,
    k_iters,
    k_tail,
    TOPK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BK_TAIL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    offs_r = tl.arange(0, BM)
    mask_r = offs_r < cnt
    pos = start + offs_r
    src = tl.load(GatherSrc + pos, mask=mask_r, other=0)
    tok = src // TOPK
    offs_n = tile * BN + tl.arange(0, BN)
    XRow = X + tok.to(tl.int64)[:, None] * stride_xm
    WCol = W + expt.to(tl.int64) * stride_we + offs_n.to(tl.int64)[None, :] * stride_wn
    SCol = S + expt.to(tl.int64) * stride_se + offs_n.to(tl.int64)[:, None] * stride_sn
    k0t = k_iters * BK
    xt, wt, st = _decode_mx_tail_load(
        XRow, WCol, SCol, mask_r, k0t, k_tail > 0, BK_TAIL
    )
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    acc = _decode_mx_k_loop(XRow, WCol, SCol, mask_r, acc, 0, k_iters, BK)
    if k_tail > 0:
        acc = tl.dot_scaled(xt, None, "bf16", wt, st, "e2m1", acc=acc, fast_math=True)
        if k_tail > 1:
            acc = _decode_mx_k_tail(
                XRow, WCol, SCol, mask_r, acc, k0t + BK_TAIL, k_tail - 1, BK, BK_TAIL
            )
    if HAS_BIAS:
        bias = tl.load(B + expt * stride_be + offs_n)
        acc = acc + bias[None, :]
    # swiglu (same convention as triton_kernels.swiglu: interleaved gelu/linear)
    gelu, linear = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
    gelu = tl.minimum(gelu, limit)
    linear = tl.clamp(linear, -limit, limit)
    sg = gelu / (1 + tl.exp(-alpha * gelu))
    out = tl.fma(sg, linear, sg)
    offs_o = tile * (BN // 2) + tl.arange(0, BN // 2)
    IPtrs = Inter + pos.to(tl.int64)[:, None] * stride_im + offs_o[None, :]
    tl.store(IPtrs, out.to(Inter.dtype.element_ty), mask=mask_r[:, None])


@triton.jit
def _decode_w2_item(
    Inter,
    stride_im,
    W,
    stride_we,
    stride_wn,
    S,
    stride_se,
    stride_sn,
    B,
    stride_be,
    Gate,
    Dispatch,
    Part,
    stride_ps,
    stride_pr,
    TileCounters,
    Y,
    stride_ym,
    M,
    expt,
    cnt,
    start,
    n_active,
    tile,
    split,
    k_iters_total,
    k_iters_split,
    k_tail,
    TOPK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BK_TAIL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    offs_r = tl.arange(0, BM)
    mask_r = offs_r < cnt
    pos = start + offs_r
    offs_n = tile * BN + tl.arange(0, BN)
    XRow = Inter + pos.to(tl.int64)[:, None] * stride_im
    WCol = W + expt.to(tl.int64) * stride_we + offs_n.to(tl.int64)[None, :] * stride_wn
    SCol = S + expt.to(tl.int64) * stride_se + offs_n.to(tl.int64)[:, None] * stride_sn
    it0 = split * k_iters_split
    n_it = tl.minimum(k_iters_split, k_iters_total - it0)
    k0t = k_iters_total * BK
    last = split == SPLIT_K - 1
    xt, wt, st = _decode_mx_tail_load(
        XRow, WCol, SCol, mask_r, k0t, last & (k_tail > 0), BK_TAIL
    )
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    acc = _decode_mx_k_loop(XRow, WCol, SCol, mask_r, acc, it0 * BK, n_it, BK)
    if last & (k_tail > 0):
        acc = tl.dot_scaled(xt, None, "bf16", wt, st, "e2m1", acc=acc, fast_math=True)
        if k_tail > 1:
            acc = _decode_mx_k_tail(
                XRow, WCol, SCol, mask_r, acc, k0t + BK_TAIL, k_tail - 1, BK, BK_TAIL
            )
    if HAS_BIAS and split == 0:
        bias = tl.load(B + expt * stride_be + offs_n)
        acc = acc + bias[None, :]
    PPtrs = (
        Part
        + split * stride_ps
        + pos.to(tl.int64)[:, None] * stride_pr
        + offs_n[None, :]
    )
    tl.store(PPtrs, acc, mask=mask_r[:, None])
    tl.debug_barrier()
    done = tl.atomic_add(TileCounters + tile, 1, sem="acq_rel", scope="gpu")
    if done == n_active * SPLIT_K - 1:
        # last contribution to this N-tile: gate-weighted top-k combine
        for t0 in range(0, M, BT):
            offs_t = t0 + tl.arange(0, BT)
            mask_t = offs_t < M
            y = tl.zeros([BT, BN], dtype=tl.float32)
            for j in tl.static_range(TOPK):
                p = tl.load(Dispatch + offs_t * TOPK + j, mask=mask_t, other=-1)
                mask_p = mask_t & (p >= 0)
                g = tl.load(Gate + p, mask=mask_p, other=0.0).to(tl.float32)
                v = tl.zeros([BT, BN], dtype=tl.float32)
                for sk in tl.static_range(SPLIT_K):
                    v += tl.load(
                        Part
                        + sk * stride_ps
                        + p.to(tl.int64)[:, None] * stride_pr
                        + offs_n[None, :],
                        mask=mask_p[:, None],
                        other=0.0,
                        cache_modifier=".cv",
                    )
                # per-expert contribution rounded to bf16 (RNE) like matmul_ogs' scratch
                c = (g[:, None] * v).to(tl.uint32, bitcast=True)
                c = (c + 0x7FFF + ((c >> 16) & 1)) & 0xFFFF0000
                y += c.to(tl.float32, bitcast=True)
            YPtrs = Y + offs_t.to(tl.int64)[:, None] * stride_ym + offs_n[None, :]
            tl.store(YPtrs, y.to(Y.dtype.element_ty), mask=mask_t[:, None])


@triton.jit
def _decode_sleep():
    # back off a spinning wave (~64 clocks per unit) to keep L2 atomics free
    tl.inline_asm_elementwise(
        "s_sleep 2\n v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _decode_moe_fused_kernel(
    X,
    stride_xm,
    W1,
    stride_w1e,
    stride_w1n,
    S1,
    stride_s1e,
    stride_s1n,
    B1,
    stride_b1e,
    W2,
    stride_w2e,
    stride_w2n,
    S2,
    stride_s2e,
    stride_s2n,
    B2,
    stride_b2e,
    Inter,
    stride_im,
    Part,
    stride_ps,
    stride_pr,
    SliceSizes,
    SliceOffs,
    GatherSrc,
    Gate,
    Dispatch,
    Ctrl,  # claim, exit, per-slot W1 completion, per-tile W2 completion
    Y,
    stride_ym,
    M,
    y_pad_start,
    y_pad_end,
    alpha,
    limit,
    n_tiles1,
    k_iters1,
    k_tail1,
    n_tiles2,
    k_iters2,
    k_split2,
    k_tail2,
    E,
    E_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    BM: tl.constexpr,
    BN1: tl.constexpr,
    BK1: tl.constexpr,
    BN2: tl.constexpr,
    BK2: tl.constexpr,
    BK_TAIL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BT: tl.constexpr,
    HAS_B1: tl.constexpr,
    HAS_B2: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
):
    # Persistent single launch: work items are claimed in order from a device
    # counter (all W1 items precede all W2 items), so a W2 item only ever waits
    # on W1 items already claimed by running programs -> no deadlock whatever
    # the residency. The last program to exit resets the control counters.
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    SlotDone = Ctrl + 2
    TileDone = Ctrl + 2 + E_PAD
    offs_e = tl.arange(0, E_PAD)
    sizes = tl.load(SliceSizes + offs_e, mask=offs_e < E, other=0)
    offs_all = tl.load(SliceOffs + offs_e, mask=offs_e < E, other=0)
    nz = (sizes > 0).to(tl.int32)
    rank = tl.cumsum(nz, 0) - 1
    n_active = tl.sum(nz, 0)
    n_w1 = n_active * n_tiles1
    total = n_w1 + n_active * SPLIT_K * n_tiles2
    if pid == 0:
        offs_c = tl.arange(0, PAD_BLOCK)
        for m in range(0, M):
            for c0 in range(y_pad_start, y_pad_end, PAD_BLOCK):
                offs_p = c0 + offs_c
                tl.store(
                    Y + m * stride_ym + offs_p,
                    tl.zeros([PAD_BLOCK], Y.dtype.element_ty),
                    mask=offs_p < y_pad_end,
                )
    item = tl.atomic_add(Ctrl, 1, sem="relaxed", scope="gpu")
    while item < total:
        nxt = tl.atomic_add(Ctrl, 1, sem="relaxed", scope="gpu")
        if item < n_w1:
            slot = item // n_tiles1
            tile = item % n_tiles1
        else:
            j = item - n_w1
            tile = j % n_tiles2
            slot = (j // n_tiles2) // SPLIT_K
        sel = (nz > 0) & (rank == slot)
        expt = tl.sum(tl.where(sel, offs_e, 0), 0)
        cnt = tl.sum(tl.where(sel, sizes, 0), 0)
        start = tl.sum(tl.where(sel, offs_all, 0), 0)
        if item < n_w1:
            _decode_w1_item(
                X,
                stride_xm,
                W1,
                stride_w1e,
                stride_w1n,
                S1,
                stride_s1e,
                stride_s1n,
                B1,
                stride_b1e,
                Inter,
                stride_im,
                GatherSrc,
                expt,
                cnt,
                start,
                tile,
                alpha,
                limit,
                k_iters1,
                k_tail1,
                TOPK,
                BM,
                BN1,
                BK1,
                BK_TAIL,
                HAS_B1,
            )
            tl.debug_barrier()
            tl.atomic_add(SlotDone + slot, 1, sem="release", scope="gpu")
        else:
            split = ((item - n_w1) // n_tiles2) % SPLIT_K
            ready = tl.atomic_add(SlotDone + slot, 0, sem="acquire", scope="gpu")
            while ready < n_tiles1:
                _decode_sleep()
                ready = tl.atomic_add(SlotDone + slot, 0, sem="acquire", scope="gpu")
            tl.debug_barrier()
            _decode_w2_item(
                Inter,
                stride_im,
                W2,
                stride_w2e,
                stride_w2n,
                S2,
                stride_s2e,
                stride_s2n,
                B2,
                stride_b2e,
                Gate,
                Dispatch,
                Part,
                stride_ps,
                stride_pr,
                TileDone,
                Y,
                stride_ym,
                M,
                expt,
                cnt,
                start,
                n_active,
                tile,
                split,
                k_iters2,
                k_split2,
                k_tail2,
                TOPK,
                BM,
                BN2,
                BK2,
                BK_TAIL,
                SPLIT_K,
                BT,
                HAS_B2,
            )
        item = nxt
    tl.debug_barrier()
    # Reset ctrl to zero from the last exiting CTA for CUDA/HIP graph replay.
    gone = tl.atomic_add(Ctrl + 1, 1, sem="acq_rel", scope="gpu")
    if gone == n_prog - 1:
        offs_c = tl.arange(0, PAD_BLOCK)
        n_ctrl = 2 + E_PAD + n_tiles2
        for c0 in range(0, n_ctrl, PAD_BLOCK):
            tl.store(
                Ctrl + c0 + offs_c,
                tl.zeros([PAD_BLOCK], tl.int32),
                mask=c0 + offs_c < n_ctrl,
            )
