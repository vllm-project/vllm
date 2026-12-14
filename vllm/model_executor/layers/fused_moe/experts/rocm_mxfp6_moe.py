# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MXFP6 (OCP MX E2M3 / E3M2) weight-only MoE for AMD CDNA4 (gfx950).

The expert weights are re-tiled at load into `RocmMxfp6LinearKernel`'s layout,
one tile matrix per expert, and the expert GEMMs convert them to bf16 in
registers: small batches with `_mxfp6_tile`, larger ones with a pipelined
`tl.dot` kernel. The features these do not cover dequantize the experts and
run the bf16 `TritonExperts`.
"""

import os

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.kernels.linear.mxfp6.rocm_native import (
    _a_row_layout,
    _dequant,
    _mfma_layout,
    _mxfp6_tile,
    repack_mxfp6_weight,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    _weights_host_resident,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.triton_utils import gl, gluon, tl, triton


@gluon.jit
def _block_rows(sorted_ids_ptr, pid_m, num_valid, BM: gl.constexpr, L: gl.constexpr,
                NAIVE: gl.constexpr):  # fmt: skip
    offs = gl.arange(0, BM, L)
    if NAIVE:
        rows = gl.where(offs == 0, pid_m, num_valid)
    else:
        rows = gl.load(sorted_ids_ptr + pid_m * BM + offs)
    return rows


@gluon.jit
def _mxfp6_moe_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    topk_weights_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_ptr,
    N,
    K,
    Kp,
    num_valid,
    top_k,
    stride_xm,
    stride_we,
    stride_w,
    stride_se,
    stride_s,
    stride_om,
    FMT: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    KW: gl.constexpr,
    WN: gl.constexpr,
    MUL_WEIGHT: gl.constexpr,
    EVEN_K: gl.constexpr,
    NAIVE: gl.constexpr,
):
    """Row t of the sorted block, for its expert e: out[t] = x[t // top_k] @
    W_e[n0:n0 + BN]^T, times topk_weights[t] if MUL_WEIGHT. NAIVE: block i is
    the single routed row i and expert_ids are the flat topk_ids."""
    LO: gl.constexpr = gl.SliceLayout(0, _mfma_layout(KW, WN))
    pid_m = gl.program_id(0)
    if pid_m * BM >= gl.load(num_post_ptr):
        return
    n0 = gl.program_id(1) * BN
    tok = _block_rows(
        sorted_ids_ptr, pid_m, num_valid, BM, gl.SliceLayout(1, LO), NAIVE
    )
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, LO))
    valid = tok < num_valid
    out_ptrs = out_ptr + tok[:, None] * stride_om + on[None, :]
    mask = valid[:, None] & (on[None, :] < N)
    e = gl.load(expert_ids_ptr + pid_m).to(gl.int64)
    if e == -1:  # expert on another EP rank
        gl.store(out_ptrs, gl.zeros([BM, BN], out_ptr.dtype.element_ty, LO), mask=mask)
        return
    a_tok = _block_rows(
        sorted_ids_ptr, pid_m, num_valid, BM, _a_row_layout(KW, WN), NAIVE
    )
    r = _mxfp6_tile(
        x_ptr, w_ptr + e * stride_we, s_ptr + e * stride_se,
        gl.where(a_tok < num_valid, a_tok // top_k, 0), n0, K, Kp // (256 * KW),
        stride_xm, stride_w, stride_s, FMT, BM, BN, KW, WN, EVEN_K,
    )  # fmt: skip
    if MUL_WEIGHT:
        r *= gl.load(topk_weights_ptr + tok, mask=valid, other=0.0)[:, None]
    gl.store(out_ptrs, r.to(out_ptr.dtype.element_ty), mask=mask)


# `_cvt_bf16` with unpacked operands: one block (three int64 and its fp32
# scale) to 16 registers of bf16 pairs.
_PK32_CONS = ",".join(["=v"] * 16 + ["v"] * 4 + [f"~{{v{i}}}" for i in range(22)])


def _pk32_asm(fmt: str) -> str:
    op = "bf16_fp6" if fmt == "e2m3" else "bf16_bf6"
    return (
        "v_mov_b64 v[0:1], $16\nv_mov_b64 v[2:3], $17\nv_mov_b64 v[4:5], $18\n"
        f"s_nop 1\nv_cvt_scalef32_pk32_{op} v[6:21], v[0:5], $19\ns_nop 1\n"
        + "\n".join(f"v_mov_b32 ${i}, v{6 + i}" for i in range(16))
    )


@triton.jit
def _mxfp6_moe_dot_kernel(
    x_ptr, w_ptr, s_ptr, out_ptr, topk_weights_ptr, sorted_ids_ptr, expert_ids_ptr,
    num_post_ptr, N, K, Kp, num_valid, top_k, stride_xm, stride_we, stride_w,
    stride_se, stride_s, stride_om, ASM: tl.constexpr, CONS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MUL_WEIGHT: tl.constexpr,
):  # fmt: skip
    """`_mxfp6_moe_kernel` for compute-bound batches: tl.dot over BK-wide k
    steps, which Triton pipelines through LDS, with grouped M ordering."""
    GROUP_M: tl.constexpr = 8
    NB: tl.constexpr = BK // 32
    pid = tl.program_id(0)
    num_m = tl.cdiv(tl.load(num_post_ptr), BM)
    num_n = tl.cdiv(N, BN)
    first_m = pid // (GROUP_M * num_n) * GROUP_M
    group_m = min(num_m - first_m, GROUP_M)
    if group_m <= 0:
        return
    pid_m = first_m + pid % group_m
    pid_n = pid % (GROUP_M * num_n) // group_m
    if pid_n >= num_n:
        return
    tok = tl.load(sorted_ids_ptr + pid_m * BM + tl.arange(0, BM))
    valid = tok < num_valid
    on = pid_n * BN + tl.arange(0, BN)
    out_ptrs = out_ptr + tok[:, None] * stride_om + on[None, :]
    mask = valid[:, None] & (on[None, :] < N)
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if e == -1:  # expert on another EP rank
        tl.store(out_ptrs, tl.zeros([BM, BN], out_ptr.dtype.element_ty), mask=mask)
        return
    ok = tl.arange(0, BK)
    a_ptrs = x_ptr + tl.where(valid, tok // top_k, 0)[:, None] * stride_xm + ok[None, :]
    w_ptrs = (
        w_ptr + e * stride_we + ((on // 16) * (16 * stride_w) + on % 16 * 8)[:, None]
    )
    s_ptrs = s_ptr + e * stride_se + (on * stride_s)[:, None]
    blk = tl.arange(0, NB)[None, :]
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, Kp, BK, num_stages=2):
        a = tl.load(
            a_ptrs + k0, mask=valid[:, None] & (ok[None, :] < K - k0), other=0.0
        )
        b = blk + k0 // 32
        w = w_ptrs + b // 8 * 384 + b % 8
        scale = (tl.load(s_ptrs + b).to(tl.int32) << 23).to(tl.float32, bitcast=True)
        r = tl.inline_asm_elementwise(
            ASM, CONS, [tl.load(w), tl.load(w + 128), tl.load(w + 256), scale],
            dtype=(tl.int32,) * 16, is_pure=True, pack=1,
        )  # fmt: skip
        # Register i holds elements 2i (low half) and 2i + 1 of the block.
        o = [
            tl.join(
                (v << 16).to(tl.float32, bitcast=True).to(tl.bfloat16),
                (v & -65536).to(tl.float32, bitcast=True).to(tl.bfloat16),
            )
            for v in r
        ]
        t = tl.join(
            tl.join(
                tl.join(tl.join(o[0], o[1]), tl.join(o[2], o[3])),
                tl.join(tl.join(o[4], o[5]), tl.join(o[6], o[7])),
            ),
            tl.join(
                tl.join(tl.join(o[8], o[9]), tl.join(o[10], o[11])),
                tl.join(tl.join(o[12], o[13]), tl.join(o[14], o[15])),
            ),
        )  # [BN, NB, p, i0, i1, i2, i3] with element 2i + p
        wt = tl.reshape(tl.permute(t, (0, 1, 6, 5, 4, 3, 2)), (BN, BK))
        acc = tl.dot(a, tl.trans(wt), acc)
    if MUL_WEIGHT:
        acc *= tl.load(topk_weights_ptr + tok, mask=valid, other=0.0)[:, None]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)


# Rows of the `_mxfp6_moe_dot_kernel` blocks, used above 32 tokens per expert.
_DOT_BLOCK_M = 128


def _moe_cfg(num_blocks: int, block_m: int, N: int, Kp: int) -> tuple[int, int, int]:
    """(BN, KW, WN) for about num_blocks routed [block_m, Kp] x [Kp, N] tiles.
    Swept on MI350X: split K while too few CTAs would stream the weights."""
    kw = 1
    while num_blocks * N // 64 * kw < 256 and kw < 4 and (Kp // 256) % (2 * kw) == 0:
        kw *= 2
    if kw > 1:
        return 32, kw, 2
    # N is padded to 64: a 128-wide tile must not run past the last expert.
    return (128, 1, 2) if block_m == 32 and triton.cdiv(N, 64) % 2 == 0 else (64, 1, 4)


def _mxfp6_moe_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_post: torch.Tensor,
    num_valid: int,
    top_k: int,
    block_m: int,
    fmt: str,
) -> None:
    N, K = out.shape[-1], x.shape[-1]
    Kp = w.shape[-1] * 32 // 3
    naive = sorted_ids is None  # one block per routed row
    num_m = num_valid if naive else triton.cdiv(sorted_ids.numel(), block_m)
    if block_m == _DOT_BLOCK_M:
        n64 = triton.cdiv(N, 64)  # padded N in 64-row tiles
        bn = 256 if n64 % 4 == 0 else 128 if n64 % 2 == 0 else 64
        _mxfp6_moe_dot_kernel[(num_m * triton.cdiv(N, bn),)](
            x, w, w_scale, out, topk_weights, sorted_ids, expert_ids, num_post, N, K,
            Kp, num_valid, top_k, x.stride(0), *w.stride()[:2], *w_scale.stride()[:2],
            out.stride(-2), ASM=_pk32_asm(fmt), CONS=_PK32_CONS, BM=block_m, BN=bn,
            BK=128 if bn == 256 else 64, MUL_WEIGHT=topk_weights is not None,
            num_warps=8 if bn == 256 else 4,
        )  # fmt: skip
        return
    E = w.shape[0]
    # Each expert routed to pads its tokens to whole blocks.
    num_blocks = min(E, num_valid) * triton.cdiv(triton.cdiv(num_valid, E), block_m)
    bn, kw, wn = _moe_cfg(num_blocks, block_m, N, Kp)
    _mxfp6_moe_kernel[(num_m, triton.cdiv(N, bn))](
        x, w, w_scale, out, topk_weights, sorted_ids, expert_ids, num_post, N, K,
        Kp, num_valid, top_k, x.stride(0), *w.stride()[:2], *w_scale.stride()[:2],
        out.stride(-2), FMT=fmt, BM=block_m, BN=bn, KW=kw, WN=wn,
        MUL_WEIGHT=topk_weights is not None, EVEN_K=Kp == K, NAIVE=naive,
        num_warps=kw * wn,
    )  # fmt: skip


@triton.jit
def _mxfp8_qdq_kernel(x_ptr, o_ptr, M, K, sxm, som, BLOCK_K: tl.constexpr):
    """One program per row segment: MXFP8 quant+dequant, same math as
    `mxfp8_e4m3_quantize` (scale = ceil(log2(amax / 448)), E4M3 round-to-nearest)."""
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs < K) & (m < M)
    x = tl.load(x_ptr + m * sxm + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.reshape(x, (BLOCK_K // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = (x * tl.exp2(127.0 - sb)[:, None]).to(tl.float8e4nv).to(tl.float32)
    y = tl.reshape(q * tl.exp2(sb - 127.0)[:, None], (BLOCK_K,))
    tl.store(o_ptr + m * som + offs, y.to(o_ptr.dtype.element_ty), mask=mask)


def _mxfp8_qdq(x: torch.Tensor) -> torch.Tensor:
    """Fake-quantize a bf16 [M, K] activation to MXFP8 (E4M3, 1x32 E8M0 blocks)."""
    x = x.contiguous()
    M, K = x.shape
    assert K % 32 == 0
    out = torch.empty_like(x)
    bk = 128 if K % 128 == 0 else 32
    _mxfp8_qdq_kernel[(M, triton.cdiv(K, bk))](
        x, out, M, K, x.stride(0), out.stride(0), BLOCK_K=bk, num_warps=1
    )
    return out


def _fp6_to_fp8_e4m3(w: torch.Tensor, fmt: str) -> torch.Tensor:
    """Exact unscaled repack of checkpoint-packed MXFP6 [E, R, 3C/4] to E4M3 [E, R, C]
    (every E2M3 / E3M2 value is representable in E4M3; the E8M0 block scales stay)."""
    from vllm.model_executor.layers.quantization.utils.mxfp6_utils import dequant_mxfp6

    E, R, Cp = w.shape
    C = Cp * 4 // 3
    out = torch.empty((E, R, C), dtype=torch.float8_e4m3fn, device=w.device)
    ones = torch.full((1, R, C // 32), 127, dtype=torch.uint8, device=w.device)
    for e in range(E):
        out[e] = dequant_mxfp6(
            w[e : e + 1], ones, float_dtype=torch.bfloat16, quant_dtype=f"fp6_{fmt}"
        )[0].to(torch.float8_e4m3fn)
    return out


class RocmMxfp6Experts(TritonExperts):
    """MXFP6 weight-only (W6A16) MoE experts for gfx950."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        self.fmt = "e2m3" if quant_config._w1.dtype == "mxfp6_e2m3" else "e3m2"
        # W6A8: MXFP8 activation QDQ in front of both expert GEMMs.
        mode = os.environ.get("VLLM_ROCM_MXFP6_MOE_ACT_QDQ")
        self.act_qdq = mode == "mxfp8"
        # AITER FlyDSL MXFP6 grouped MoE (ROCm/aiter PR 8942): W6A8 (E4M3 activations)
        # or W6A6 (activations in the weights' MXFP6 format), activation quantization
        # fused into the kernels; replaces the emulated path entirely.
        self.fly_a_fmt = {"flydsl_a8": "e4m3", "flydsl_a6": self.fmt}.get(mode)
        self._fly = None
        if self.fly_a_fmt is not None:
            from vllm.model_executor.layers.fused_moe.activation import (
                ApplyMoEActivationConfig,
            )

            cfg = ApplyMoEActivationConfig.from_configs(moe_config, quant_config)
            self.fly_swiglu = (float(cfg.alpha), float(cfg.clamp_limit or 0.0))
        # Batches above this many tokens run on the native AITER MXFP8 W8A8 kernel
        # (compute-bound regime), smaller ones on the 6-bit-weight kernels.
        self.w8_min_tokens = int(os.environ.get("VLLM_ROCM_MXFP6_W8A8_MIN_TOKENS", "192"))
        self._w8 = None
        # `TritonExperts.apply` only ever sees dequantized weights.
        self.w1_scale_val = quant_config.w1_scale
        self.w2_scale_val = quant_config.w2_scale
        quant_config._w1.scale = quant_config._w2.scale = None

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_rocm() and current_platform.supports_mx()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (
            weight_key in (kMxfp6E2M3Static, kMxfp6E3M2Static)
            and activation_key is None
        )

    def _process_weights_flydsl(self, layer: torch.nn.Module) -> None:
        from aiter.ops.flydsl import prepare_mxfp6_moe_packed_weights

        self._fly = prepare_mxfp6_moe_packed_weights(
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
            a_fmt=self.fly_a_fmt,
            w_fmt=self.fmt,
        )
        # The prepared layer owns the weights now: keep shape-only views (the
        # modular kernel reads the logical sizes from them) on 1-element storage.
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            p = getattr(layer, name)
            stub = torch.empty(1, dtype=p.dtype, device=p.device).as_strided(
                p.shape, (0,) * p.dim()
            )
            replace_parameter(layer, name, stub)
        self.w1_scale_val, self.w2_scale_val = (
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )
        torch.cuda.empty_cache()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.fly_a_fmt is not None:
            return self._process_weights_flydsl(layer)
        if self.act_qdq and self.w8_min_tokens < 1 << 30:
            from vllm._aiter_ops import rocm_aiter_ops

            w13 = _fp6_to_fp8_e4m3(layer.w13_weight.data, self.fmt)
            w2 = _fp6_to_fp8_e4m3(layer.w2_weight.data, self.fmt)
            self._w8 = rocm_aiter_ops.shuffle_mxfp8_moe_weights(
                w13, w2, layer.w13_weight_scale.data, layer.w2_weight_scale.data
            )
        for name in ("w13", "w2"):
            weight = getattr(layer, f"{name}_weight")
            w, scale = repack_mxfp6_weight(
                weight.data, getattr(layer, f"{name}_weight_scale").data
            )
            # A view keeps the logical N that `moe_problem_size` reads.
            replace_parameter(layer, f"{name}_weight", w[:, : weight.shape[1]])
            replace_parameter(layer, f"{name}_weight_scale", scale)
        self.w1_scale_val, self.w2_scale_val = (
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )

    def _apply_w8a8(
        self, output, hidden_states, topk_weights, topk_ids, activation, router_on_input
    ):
        """Native AITER MXFP8 x MXFP8 (FlyDSL) MoE on the exact FP8 repack of the weights."""
        from aiter import ActivationType, QuantType
        from aiter.ops.flydsl.moe_common import GateMode

        from vllm._aiter_ops import rocm_aiter_ops

        limit = self.quant_config.gemm1_clamp_limit
        if activation == MoEActivation.SILU:
            act = ActivationType.Silu.value
        elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
            act = ActivationType.Swiglu.value
        else:
            raise ValueError(f"unsupported activation {activation} for the W8A8 path")
        w13, w2, s13, s2 = self._w8
        out = rocm_aiter_ops.fused_moe(
            hidden_states, w13, w2, topk_weights.to(torch.float32),
            topk_ids.to(torch.int32), expert_mask=None, activation_method=act,
            quant_method=QuantType.per_1x32.value, doweight_stage1=router_on_input,
            w1_scale=s13, w2_scale=s2, a1_scale=None, a2_scale=None,
            gate_mode=GateMode.INTERLEAVE.value,
            swiglu_limit=0.0 if limit is None else float(limit),
            output_dtype=output.dtype,
        )  # fmt: skip
        output.copy_(out.to(output.dtype))

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        E, num_tokens, N, K, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        N2 = self.adjust_N_for_activation(N, activation)
        tokens_per_expert = num_tokens * top_k // E
        x_dtype = hidden_states.dtype
        if self._fly is not None:
            from aiter.ops.flydsl import flydsl_mxfp6_moe

            if (
                x_dtype != torch.bfloat16
                or expert_map is not None
                or apply_router_weight_on_input
                or self.w1_bias is not None
            ):
                raise NotImplementedError(
                    "AITER FlyDSL MXFP6 MoE needs bf16 activations, no expert map, "
                    "no bias, and router weights on the output"
                )
            if activation == MoEActivation.SILU:
                alpha, limit = 0.0, 0.0
            elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
                alpha, limit = self.fly_swiglu
                assert limit > 0.0, "swigluoai needs a clamp limit"
            else:
                raise NotImplementedError(f"unsupported activation {activation}")
            output.copy_(
                flydsl_mxfp6_moe(
                    hidden_states.contiguous(), self._fly, topk_weights, topk_ids,
                    swiglu_alpha=alpha, swiglu_limit=limit,
                )
            )  # fmt: skip
            return
        if self.act_qdq:
            assert x_dtype == torch.bfloat16 and self.w1_bias is None, (
                "W6A8 activation QDQ needs bf16 activations and no bias"
            )
            if self._w8 is not None and expert_map is None and num_tokens > self.w8_min_tokens:
                return self._apply_w8a8(
                    output, hidden_states, topk_weights, topk_ids, activation,
                    apply_router_weight_on_input,
                )  # fmt: skip
            hidden_states = _mxfp8_qdq(hidden_states)
        if (
            x_dtype != torch.bfloat16
            or self.w1_bias is not None
            or self._lora_context is not None
            or getattr(self, "defer_finalize", False)
            or self._uses_post_gemm2_hook(num_tokens)
        ):
            return super().apply(
                output=output,
                hidden_states=hidden_states,
                w1=_dequant(w1, self.w1_scale_val, N, K, self.fmt).to(x_dtype),
                w2=_dequant(w2, self.w2_scale_val, K, N2, self.fmt).to(x_dtype),
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                a1q_scale=None,
                a2_scale=a2_scale,
                workspace13=workspace13,
                workspace2=workspace2,
                expert_tokens_meta=expert_tokens_meta,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        block_m = 16 if tokens_per_expert <= 8 else 32
        if tokens_per_expert > 32:
            block_m = _DOT_BLOCK_M
        sorted_ids, expert_ids, num_post = _prepare_expert_assignment(
            topk_ids, {"BLOCK_SIZE_M": block_m}, num_tokens, top_k,
            E if expert_map is None else global_num_experts, expert_map,
            weights_host_resident=_weights_host_resident(w1, w2),
        )  # fmt: skip
        cache1 = _resize_cache(workspace2, (num_tokens * top_k, N))
        cache2 = _resize_cache(workspace13, (num_tokens * top_k, N2))
        cache3 = _resize_cache(workspace2, (num_tokens, top_k, K))
        route = (sorted_ids, expert_ids, num_post, topk_ids.numel())
        _mxfp6_moe_gemm(
            hidden_states, w1, self.w1_scale_val, cache1, None, *route, top_k,
            block_m, self.fmt,
        )  # fmt: skip
        self.activation(activation, cache2, cache1)
        if self.act_qdq:
            cache2.copy_(_mxfp8_qdq(cache2))
        _mxfp6_moe_gemm(
            cache2, w2, self.w2_scale_val, cache3.view(-1, K),
            None if apply_router_weight_on_input else topk_weights, *route, 1,
            block_m, self.fmt,
        )  # fmt: skip
        self._finalize_expert_output(cache3, output, topk_ids, expert_map)
