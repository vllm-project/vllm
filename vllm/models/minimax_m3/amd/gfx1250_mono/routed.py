# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The gfx1250 routed-MoE launches at 8 rows: the routed GEMM1 on the MoE
front's routes and MXFP4 rows, then the MoE-tail launch
(`moe_tail_ar.flydsl_moe_tail_ar`): GEMM2 + gather-reduce + routed scale +
shared add + the k5 one-shot all-reduce + residual add + the next norm (+ MXFP8).

Both read the routed-expert weights vLLM already holds: after load (AITER W4A4
backend, `shuffle_w4a4_moe_weights`) the parameters are transposed views of
the storage ATOM's FlyDSL preparation writes, so the operands are views.
"""

from __future__ import annotations

import torch

ROWS, HIDDEN, INTER, EXPERTS, TOPK = 8, 6144, 768, 128, 4
ALIGN = 16  # an expert's rows start on a 16-row m-tile (tile_m of both GEMMs)
CONTIGUOUS_M = 512  # 32 routes, one m-tile each at most (aiter grouped_moe_gfx1250: contiguous_m at 8 x 4 routes)
# GEMM1 at 8 rows, as ATOM tunes it (minimax_m3_gfx1250_tuned_grouped_fmoe.csv):
# tile 16 x 64 x 256, one wave x 4 K groups, 2 buffers, m-major tile ids.
GEMM1 = dict(tile_m=16, tile_n=64, tile_k=256, m_warp=1, n_warp=1, num_buffers=2, k_waves=4,
             waves_per_tensor_tdm=1, tile_order=1)  # fmt: skip
SWIGLU = 2  # aiter stage-1 epilogue code: SwiGLU-OAI (alpha 1.702, + 1 on the up half), clamp `swiglu_limit`

_BUFS: dict = {}


class ExpertOperands:
    """A layer's routed-expert operands as the FlyDSL grouped GEMMs take them (views of the parameters)."""

    __slots__ = ("w13", "w13_scale", "w2", "w2_scale")

    def __init__(self, w13, w13_scale, w2, w2_scale):
        self.w13, self.w13_scale, self.w2, self.w2_scale = w13, w13_scale, w2, w2_scale


def _storage_view(p: torch.Tensor, shape: tuple, what: str) -> torch.Tensor:
    if p.element_size() == 1 and p.dtype != torch.uint8:
        p = p.view(
            torch.uint8
        )  # e.g. float4_e2m1fn_x2 weights / float8_e8m0fnu scales: same bytes and strides
    if p.dtype != torch.uint8 or tuple(p.shape) != shape:
        raise ValueError(f"{what}: {tuple(p.shape)} {p.dtype}, expected uint8 {shape}")
    v = p.transpose(1, 2)
    if not v.is_contiguous() or v.data_ptr() != p.data_ptr():
        raise ValueError(
            f"{what}: not a transposed view of contiguous storage (strides {p.stride()})"
        )
    return v


def expert_operands(w13, w2, w13_scale, w2_scale) -> ExpertOperands:
    """`RoutedExperts.w13_weight`, `.w2_weight`, `.w13_weight_scale`, `.w2_weight_scale` of an MXFP4 layer on the
    AITER Triton W4A4 backend (preshuffled). Raises ValueError when they are not that layout."""
    e, n1, k1, n2, k2 = EXPERTS, 2 * INTER, HIDDEN, HIDDEN, INTER
    w1 = _storage_view(w13.data, (e, k1 // 2 * 16, n1 // 16), "w13_weight")
    w2_ = _storage_view(w2.data, (e, k2 // 2 * 16, n2 // 16), "w2_weight")
    s1 = _storage_view(w13_scale.data, (e, k1 // 32 * 32, n1 // 32), "w13_weight_scale")
    s2 = _storage_view(w2_scale.data, (e, k2 // 32 * 32, n2 // 32), "w2_weight_scale")
    return ExpertOperands(
        w1, s1.reshape(-1).view(torch.int32), w2_, s2.reshape(-1).view(torch.int32)
    )


class StepBuffers:
    """What GEMM1 writes for the tail launch, one set a device (the launches of a step run in order on one
    stream): the MXFP4 intermediate of every route row and its E8M0 scales, the route (psum, masked_m,
    topids_to_rows). Allocated once, outside any graph capture."""

    def __init__(self, device):
        self.a2 = torch.empty(
            (1, CONTIGUOUS_M, INTER // 2), dtype=torch.uint8, device=device
        )
        self.a2s = torch.empty(
            (1, CONTIGUOUS_M, INTER // 32), dtype=torch.uint8, device=device
        )
        self.psum = torch.zeros((EXPERTS,), dtype=torch.int32, device=device)
        self.masked_m = torch.zeros((EXPERTS,), dtype=torch.int32, device=device)
        self.rows = torch.full((ROWS, TOPK), -1, dtype=torch.int32, device=device)


def step_buffers(device) -> StepBuffers:
    key = torch.device(device)
    if key not in _BUFS:
        _BUFS[key] = StepBuffers(device)
    return _BUFS[key]


def gemm1(xq: torch.Tensor, xs: torch.Tensor, ops: ExpertOperands, topk_ids: torch.Tensor,
          bufs: StepBuffers | None = None, *, swiglu_limit: float = 7.0, lite: int = ROWS) -> StepBuffers:  # fmt: skip
    """The routed GEMM1 (gate_up + SwiGLU-OAI + MXFP4 quant) as ATOM runs it at 8 rows: AITER's grouped FlyDSL
    GEMM with `tp_gather` (it derives the route from `topk_ids` and gathers the token-major MXFP4 rows itself, so
    no sort and no quant launch runs before it). `xq` uint8 [8, 3072] + `xs` uint8 [8, 192]: the MXFP4 rows of the
    MoE input (the MoE-front launch writes them with `bq`); `topk_ids` int32 [8, 4] (-1: no route).

    Not the Triton path's bits: this GEMM's epilogue (and the front's rows) round the MXFP4 block scale up
    (AITER's default, `ceil_pow2(amax / 6)`), the Triton quant rounds it "even" (`amax + 0x200000`), so blocks
    whose |max| is in (1.5, 1.75) x 2^k get another scale; K is summed in 4 groups. Rows from the Triton
    `mxfp4_quant` are a valid input too (same layout) and keep the input side on the stock rounding."""
    from aiter.ops.flydsl.grouped_gemm_mxfp4_c4 import flydsl_grouped_gemm_a8w4_masked

    assert (
        xq.dtype == torch.uint8
        and tuple(xq.shape) == (ROWS, HIDDEN // 2)
        and xq.is_contiguous()
    )
    assert (
        xs.dtype == torch.uint8
        and tuple(xs.shape) == (ROWS, HIDDEN // 32)
        and xs.is_contiguous()
    )
    assert (
        topk_ids.dtype == torch.int32
        and tuple(topk_ids.shape) == (ROWS, TOPK)
        and topk_ids.is_contiguous()
    )
    if bufs is None:
        bufs = step_buffers(xq.device)
    flydsl_grouped_gemm_a8w4_masked(
        bufs.a2, xq, ops.w13, xs, ops.w13_scale, bufs.psum,
        n_experts=EXPERTS, contiguous_m=CONTIGUOUS_M, N=2 * INTER, K=HIDDEN,
        tile_m=GEMM1["tile_m"], tile_n=GEMM1["tile_n"], tile_k=GEMM1["tile_k"],
        m_warp=GEMM1["m_warp"], n_warp=GEMM1["n_warp"], num_buffers=GEMM1["num_buffers"],
        out_is_f16=0, a_is_fp4=1, a_preshuffled=0, stage1_act=SWIGLU, bias=None, swiglu_limit=float(swiglu_limit),
        stage1_quant_out=1, quant_scale=bufs.a2s, quant_wmma_rep=1,
        waves_per_tensor_tdm=GEMM1["waves_per_tensor_tdm"], k_waves=GEMM1["k_waves"],
        tp_gather={"topk_ids": topk_ids, "topids_to_rows": bufs.rows, "masked_m": bufs.masked_m, "align": ALIGN,
                   **({"lite": int(lite)} if lite else {})},
        tile_order=GEMM1["tile_order"],
    )  # fmt: skip
    return bufs


def gemm2_call(ops: ExpertOperands, bufs: StepBuffers):
    """The routed GEMM2's operands for the tail launch (`moe_tail_ar.Gemm2Call`); its `out` is only checked for
    size (the launch owns the grouped output: `moe_tail_ar.grouped_scratch`)."""
    from . import moe_tail_ar as TA

    grouped = TA.grouped_scratch(bufs.a2.device, CONTIGUOUS_M)
    return TA.Gemm2Call(out=grouped[:CONTIGUOUS_M], a=bufs.a2, w=ops.w2, a_scales=bufs.a2s, w_scales=ops.w2_scale,
                        m_tile_map=bufs.psum, n_experts=EXPERTS, contiguous_m=CONTIGUOUS_M, N=HIDDEN, K=INTER,
                        a_is_fp4=1)  # fmt: skip


def tail(ops: ExpertOperands, bufs: StepBuffers, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
         addend: torch.Tensor, routed_scale: float, res: torch.Tensor, norm_w: torch.Tensor, eps: float, k5: dict,
         *, fp8_out: bool = True, shared_down=None):  # fmt: skip
    """The MoE-tail launch. `topk_weights` fp32 [8, 4] (renormalized, without the routed scale), `addend` the
    shared expert's output bf16 [8, 6144] (with `shared_down` = (h E4M3 [8, 768], hs E8M0 [8, 24], down weight,
    down scales, all uint8) the launch computes it and does not read `addend`), `res` the residual after the
    attention add, `norm_w` / `eps` the NEXT norm (the next layer's input norm, or the model's final norm with
    `fp8_out` False), `k5` the context dict of `front._k5()`.
    Returns (x_q E4M3 [8, 6144], residual_out bf16, x_scale E8M0 [8, 192]), or (normed bf16, residual_out)."""
    from aiter.dist.device_communicators.custom_all_reduce import _lamport_aligned

    from . import moe_tail_ar as TA

    return TA.flydsl_moe_tail_ar(
        gemm2_call(ops, bufs), topk_ids, bufs.rows, topk_weights, addend, float(routed_scale),
        _lamport_aligned(res.contiguous()), _lamport_aligned(norm_w.contiguous()), float(eps),
        k5["inbox"], k5["ctr"], k5["slot"], k5["rank"], maxit=k5["maxit"], max_rows=k5["max_rows"],
        fp8_out=bool(fp8_out), shared_down=shared_down,
    )  # fmt: skip
