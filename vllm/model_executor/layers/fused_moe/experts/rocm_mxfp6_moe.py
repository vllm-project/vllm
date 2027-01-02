# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MXFP6 (OCP MX E2M3 / E3M2) weight-only MoE for AMD gfx942 and gfx950.

The expert weights are re-tiled at load into `RocmMxfp6LinearKernel`'s layout,
one tile matrix per expert, and the expert GEMMs convert them to bf16 in
registers: small batches with `_mxfp6_tile`, larger ones with a pipelined
`tl.dot` kernel. The features these do not cover dequantize the experts and
run the bf16 `TritonExperts`.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.kernels.linear.mxfp6.rocm import (
    RocmMxfp6LinearKernel,
    _dequant,
    repack_mxfp6_weight,
)
from vllm.model_executor.kernels.linear.mxfp6.rocm_gluon import (
    _a_row_layout,
    _mfma_layout,
    _mxfp6_tile,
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
    if not NAIVE:  # naive assignment has no padded-row count: every block is real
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
    if not current_platform.supports_mx():
        return _pk32_asm_cdna3(fmt)
    op = "bf16_fp6" if fmt == "e2m3" else "bf16_bf6"
    return (
        "v_mov_b64 v[0:1], $16\nv_mov_b64 v[2:3], $17\nv_mov_b64 v[4:5], $18\n"
        f"s_nop 1\nv_cvt_scalef32_pk32_{op} v[6:21], v[0:5], $19\ns_nop 1\n"
        + "\n".join(f"v_mov_b32 ${i}, v{6 + i}" for i in range(16))
    )


def _pk32_asm_cdna3(fmt: str) -> str:
    """`_pk32_asm` for gfx942, converting as `_cvt_bf16_cdna3` does: the
    32-bit window at bit 12t - 10 holds code 2t at bits 10..15 and code 2t + 1
    at bits 16..21, which a packed shift moves to 26..31."""
    sh, mask, bias = ("3", "0x8f808f80", "0x74007400")
    if fmt == "e3m2":
        sh, mask, bias = ("2", "0x9f009f00", "0x6c006c00")
    asm = [
        "v_mov_b64 v[0:1], $16",
        "v_mov_b64 v[2:3], $17",
        "v_mov_b64 v[4:5], $18",
        # E8M0 0 (fp32 0) to 2^-127 and 255 (inf) to NaN, as gfx950 reads them.
        "v_max_u32 v6, 0x400000, $19",
        "v_add_u32 v12, 0x800000, v6",
        "v_ashrrev_i32 v12, 31, v12",
        "v_and_b32 v12, 0x400000, v12",
        "v_or_b32 v6, v6, v12",
        f"v_mov_b32 v7, {mask}",
        f"v_mov_b32 v8, {bias}",
        "v_bfrev_b32 v9, 1",  # -0.0
        "v_mov_b32 v10, 0xa0000",  # packed shifts 0 and 10
        "v_mov_b32 v11, 0x7060302",  # selects the high halves of two dwords
    ]
    for t in range(16):
        i, s = divmod(12 * t - 10, 32)
        if t == 0:
            asm.append("v_lshlrev_b32 v12, 10, v0")
        elif i == 5:
            asm.append(f"v_lshrrev_b32 v12, {s}, v5")
        else:
            asm.append(f"v_alignbit_b32 v12, v{i + 1}, v{i}, {s}")
        asm += [
            "v_pk_lshlrev_b16 v12, v10, v12",
            f"v_pk_ashrrev_i16 v12, {sh}, v12 op_sel_hi:[0,1]",
            "v_and_b32 v12, v7, v12",
            "v_pk_mul_f16 v12, v12, v8",
            "v_fma_mix_f32 v13, v12, v6, v9 op_sel_hi:[1,0,0]",
            "v_fma_mix_f32 v14, v12, v6, v9 op_sel:[1,0,0] op_sel_hi:[1,0,0]",
            f"v_perm_b32 ${t}, v14, v13, v11",
        ]
    return "\n".join(asm)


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
        if tl.target_info.is_hip_cdna3():  # no bf16 conversion instruction
            o = [
                tl.join(v.to(tl.int16), (v >> 16).to(tl.int16)).to(
                    tl.bfloat16, bitcast=True
                )
                for v in r
            ]
        else:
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
    Swept on MI350X and MI300X: split K while too few CTAs would stream the
    weights."""
    kw = 1
    while num_blocks * N // 64 * kw < 256 and kw < 4 and (Kp // 256) % (2 * kw) == 0:
        kw *= 2
    if kw > 1:
        return 32, kw, 2
    # N is padded to 64: a 128-wide tile must not run past the last expert.
    # gfx942 is faster with 64-wide tiles throughout.
    wide = block_m == 32 and triton.cdiv(N, 64) % 2 == 0
    return (128, 1, 2) if wide and current_platform.supports_mx() else (64, 1, 4)


def _mxfp6_moe_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_post: torch.Tensor | None,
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
        # gfx942 is faster with tiles up to 128 wide.
        wide = n64 % 4 == 0 and current_platform.supports_mx()
        bn = 256 if wide else 128 if n64 % 2 == 0 else 64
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


class RocmMxfp6Experts(TritonExperts):
    """MXFP6 weight-only (W6A16) MoE experts for gfx942 and gfx950."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        self.fmt = "e2m3" if quant_config._w1.dtype == "mxfp6_e2m3" else "e3m2"
        # `TritonExperts.apply` only ever sees dequantized weights.
        self.w1_scale_val = quant_config.w1_scale
        self.w2_scale_val = quant_config.w2_scale
        quant_config._w1.scale = quant_config._w2.scale = None

    @staticmethod
    def _supports_current_device() -> bool:
        return RocmMxfp6LinearKernel.is_supported()[0]

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (
            weight_key in (kMxfp6E2M3Static, kMxfp6E3M2Static)
            and activation_key is None
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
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
        if (
            x_dtype != torch.bfloat16
            or self.w1_bias is not None
            or self._lora_context is not None
            or self.defer_finalize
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
        _mxfp6_moe_gemm(
            cache2, w2, self.w2_scale_val, cache3.view(-1, K),
            None if apply_router_weight_on_input else topk_weights, *route, 1,
            block_m, self.fmt,
        )  # fmt: skip
        self._finalize_expert_output(cache3, output, topk_ids, expert_map)
