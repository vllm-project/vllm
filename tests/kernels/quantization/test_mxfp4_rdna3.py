# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the RDNA3 (gfx1100) MXFP4 weight-only kernels: the
dense GEMM and the `RDNA3Mxfp4Experts` fused-MoE backend.

Run inside the ROCm container after building _rocm_C:
    .venv/bin/python -m pytest tests/kernels/quantization/test_mxfp4_rdna3.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA3 MXFP4 kernels are ROCm-only", allow_module_level=True)

from tests.kernels.moe.utils import make_dummy_moe_config  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.all2all_utils import (  # noqa: E402
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.rdna3_mxfp4_moe import (  # noqa: E402
    RDNA3Mxfp4Experts,
    repack_experts_rdna3,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (  # noqa: E402
    FusedMoEKernel,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)
from vllm.platforms.rocm import on_gfx1100  # noqa: E402

E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

pytestmark = pytest.mark.skipif(
    not on_gfx1100(), reason="RDNA3 MXFP4 kernels require gfx1100"
)


def _dequant_ref(w_packed: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """[N, K/2] uint8 (E2M1) + [N, K/32] uint8 (E8M0) -> [N, K] fp32."""
    N, k_half = w_packed.shape
    K = k_half * 2
    lo = (w_packed & 0xF).to(torch.long)  # even K
    hi = (w_packed >> 4).to(torch.long)  # odd K
    codes = torch.stack([lo, hi], dim=-1).reshape(N, K)  # interleave even/odd
    sign = torch.where((codes & 0x8) != 0, -1.0, 1.0)
    mag = E2M1_MAG.to(w_packed.device)[codes & 0x7]
    scale = torch.pow(2.0, scale_e8m0.float() - 127.0)  # [N, K/32]
    scale = scale.repeat_interleave(32, dim=1)  # [N, K]
    return sign * mag * scale


def _repack(w_packed, scale_e8m0):
    b_q = w_packed.contiguous().view(torch.int32).t().contiguous()  # [K/8, N]
    b_scale = scale_e8m0.t().contiguous()  # [K/32, N]
    return b_q, b_scale


def _assert_within_rounding(out, x, w_deq):
    """Bound the error by eps * sum|x||w|: a K-term dot product rounds with the
    accumulated magnitude, not with the result."""
    ref = x.double() @ w_deq.double().t()
    accum = x.abs().double() @ w_deq.abs().double().t()
    tol = 0.5 * torch.finfo(out.dtype).eps * accum + 1e-3
    err = (out.double() - ref).abs()
    worst = int(err.nan_to_num(float("inf")).argmax())
    assert bool((err <= tol).all()), (
        f"error {err.flatten()[worst]:.4f} exceeds the rounding bound "
        f"{tol.flatten()[worst]:.4f} at flat index {worst} "
        f"(got {out.flatten()[worst]}, expected {ref.flatten()[worst]:.4f})"
    )


# "cancel": each half of K sums to +-2^16, past the fp16 max, and the total is
# 0. "overflow": the second half sums to -2^15, so the total is +2^15, which
# fits. A reduction that rounds partial sums to fp16 gives NaN or inf.
PARTIAL_SUM_CASES = ["cancel", "overflow"]


def _partial_sum_weights(lead, N, K, case, dev):
    """MXFP4 weights for `x = 256` everywhere; K is a power of two >= 512."""
    # E2M1 0x2 is +1.0 and 0xA is -1.0; |w| = 512 / K so that 256 * |w| * K/2
    # is 2^16, and E8M0 127 is a scale of 1.
    e = 127 + 9 - (K.bit_length() - 1)
    w_packed = torch.full((*lead, N, K // 2), 0x22, dtype=torch.uint8, device=dev)
    w_packed[..., K // 4 :] = 0xAA
    scale_e8m0 = torch.full((*lead, N, K // 32), e, dtype=torch.uint8, device=dev)
    if case == "overflow":
        scale_e8m0[..., K // 64 :] = e - 1
    return w_packed, scale_e8m0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [1, 16, 64, 128])
@pytest.mark.parametrize("N,K", [(64, 256), (256, 512), (128, 4096)])
def test_mxfp4_wmma_matches_dequant_reference(dtype, M, N, K):
    torch.manual_seed(0)
    dev = "cuda"
    # Random E2M1 codes (full 0..255 byte = two 4-bit codes) and mild E8M0
    # scales centered on 127 (== 2^0) to stay well inside fp16/bf16 range.
    w_packed = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
    scale_e8m0 = torch.randint(124, 131, (N, K // 32), dtype=torch.uint8, device=dev)
    x = torch.randn(M, K, dtype=dtype, device=dev) * 0.1

    b_q, b_scale = _repack(w_packed, scale_e8m0)
    out = torch.ops._rocm_C.mxfp4_gemm_rdna3(x, b_q, b_scale)

    assert out.shape == (M, N)
    # Full-range E2M1 codes: at K=4096 sum|x||w| is ~2e3 while the sums cancel
    # down to ~1e2, and rounding the exact result to bf16 already misses by ~0.5,
    # so a fixed atol cannot work. Measured slack is ~7x (the kernel lands at
    # 0.06-0.08 of the bound, roughly twice the output-rounding floor).
    _assert_within_rounding(out, x, _dequant_ref(w_packed, scale_e8m0))


def _swigluoai_interleaved(h: torch.Tensor) -> torch.Tensor:
    gate = h[..., ::2].clamp(max=7.0)
    up = h[..., 1::2].clamp(-7.0, 7.0)
    return (up + 1.0) * gate * torch.sigmoid(1.702 * gate)


# The fp16 exponent add leaves the normal range at s8 <= 113 and >= 141;
# 114 and 140 are the edges that still fit.
@pytest.mark.parametrize("s8", [100, 111, 113, 114, 140, 141, 150])
@pytest.mark.parametrize("M", [1, 8, 16, 64, 128])
def test_mxfp4_gemm_extreme_scales_fp16(s8, M):
    """Out-of-range scales round into the subnormals or saturate to the largest
    finite value instead of wrapping into the sign and exponent bits."""
    torch.manual_seed(0)
    dtype = torch.float16
    dev = "cuda"
    N, K = 64, 64
    w_packed = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
    scale_e8m0 = torch.full((N, K // 32), s8, dtype=torch.uint8, device=dev)
    w = _dequant_ref(w_packed, scale_e8m0).double()
    if M > 8:
        # The WMMA path (M > 8) feeds weights in the activation dtype; the
        # scalar GEMV keeps them in fp32.
        fmax = torch.finfo(dtype).max
        w = w.clamp(-fmax, fmax).to(dtype).double()
    x_scale = min(1e3, 1.0 / (K * float(w.abs().max())))
    x = (torch.randn(M, K, device=dev) * x_scale).to(dtype)

    ref = x.double() @ w.t()
    b_q, b_scale = _repack(w_packed, scale_e8m0)
    out = torch.ops._rocm_C.mxfp4_gemm_rdna3(x, b_q, b_scale)

    finfo = torch.finfo(dtype)
    tol = finfo.eps * (x.double().abs() @ w.abs().t()) + finfo.smallest_normal
    err = (out.double() - ref).abs()
    assert bool(torch.isfinite(out).all())
    assert bool((err <= tol).all()), f"max error {err.max():.3e}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", PARTIAL_SUM_CASES)
@pytest.mark.parametrize("K", [512, 4096])
@pytest.mark.parametrize("M", [1, 8, 16, 64, 128])
def test_mxfp4_gemm_partial_sums_past_fp16_range(M, K, case, dtype):
    """Partial sums past the fp16 range: the reduction must not round them to
    the output dtype."""
    dev = "cuda"
    N = 64
    w_packed, scale_e8m0 = _partial_sum_weights((), N, K, case, dev)
    x = torch.full((M, K), 256.0, dtype=dtype, device=dev)

    b_q, b_scale = _repack(w_packed, scale_e8m0)
    out = torch.ops._rocm_C.mxfp4_gemm_rdna3(x, b_q, b_scale)
    _assert_within_rounding(out, x, _dequant_ref(w_packed, scale_e8m0))


def _make_mxfp4_moe(E, K, N, top_k, activation, with_bias, dtype, dev):
    """Random MXFP4 experts, packed for `RDNA3Mxfp4Experts`, plus a
    dequantize-then-matmul reference."""

    def rand_mxfp4(rows, cols):
        packed = torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8)
        scale = torch.randint(122, 126, (E, rows, cols // 32), dtype=torch.uint8)
        return packed.to(dev), scale.to(dev)

    w13, w13_s = rand_mxfp4(2 * N, K)
    w2, w2_s = rand_mxfp4(K, N)
    w13_ref = torch.stack([_dequant_ref(w13[e], w13_s[e]) for e in range(E)])
    w2_ref = torch.stack([_dequant_ref(w2[e], w2_s[e]) for e in range(E)])
    bias_init = torch.randn if with_bias else torch.zeros
    b13 = bias_init(E, 2 * N, device=dev)
    b2 = bias_init(E, K, device=dev)

    def reference(x, topk_weights, topk_ids, weight_on_input=False):
        ref = torch.zeros(x.shape[0], K, device=dev)
        for m in range(x.shape[0]):
            for j in range(top_k):
                e, w = topk_ids[m, j], topk_weights[m, j]
                xm = (w * x[m].float()).to(dtype) if weight_on_input else x[m]
                h = xm.float() @ w13_ref[e].t() + b13[e]
                if activation == MoEActivation.SWIGLUOAI:
                    a = _swigluoai_interleaved(h)
                else:
                    a = F.silu(h[:N]) * h[N:]
                y = a.to(dtype).float() @ w2_ref[e].t() + b2[e]
                ref[m] += y if weight_on_input else w * y
        return ref

    deinterleave = activation == MoEActivation.SWIGLUOAI
    b_q13, b_s13 = repack_experts_rdna3(w13, w13_s, deinterleave=deinterleave)
    b_q2, b_s2 = repack_experts_rdna3(w2, w2_s, deinterleave=False)
    b13_packed = torch.cat([b13[:, ::2], b13[:, 1::2]], 1) if deinterleave else b13
    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_scale=b_s13,
        w2_scale=b_s2,
        w1_bias=b13_packed.to(dtype) if with_bias else None,
        w2_bias=b2.to(dtype) if with_bias else None,
    )
    moe_config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=K,
        intermediate_size=N,
        in_dtype=dtype,
        activation=activation,
    )
    experts = RDNA3Mxfp4Experts(moe_config, quant_config)
    return experts, b_q13, b_q2, reference


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 3, 16, 64, 256])
@pytest.mark.parametrize(
    "activation, with_bias",
    [
        # No bias: the down GEMM reduces over top_k in its epilogue.
        (MoEActivation.SILU, False),
        # GPT-OSS: interleaved gate/up, per-expert bias, constants not passed
        # in the quant config (as on the Quark path); reduced in Python.
        (MoEActivation.SWIGLUOAI, True),
    ],
)
def test_rdna3_mxfp4_experts_match_dequant_reference(M, activation, with_bias, dtype):
    """`RDNA3Mxfp4Experts.apply` against a dequantize-then-matmul MoE, with K
    and N past one 256-wide tile in both GEMMs."""
    E, K, N, top_k = 8, 1024, 512, 4
    dev = "cuda"
    torch.manual_seed(0)
    experts, b_q13, b_q2, reference = _make_mxfp4_moe(
        E, K, N, top_k, activation, with_bias, dtype, dev
    )

    x = torch.randn(M, K, device=dev, dtype=dtype)
    topk_weights, topk_ids = torch.randn(M, E, device=dev).softmax(-1).topk(top_k)
    topk_ids = topk_ids.to(torch.int32)
    ref = reference(x, topk_weights, topk_ids)

    ws13, ws2, out_shape = experts.workspace_shapes(
        M, N, K, top_k, E, E, None, activation
    )
    out = torch.empty(out_shape, device=dev, dtype=dtype)
    experts.apply(
        out,
        x,
        b_q13,
        b_q2,
        topk_weights,
        topk_ids,
        activation,
        E,
        None,
        None,
        None,
        torch.empty(ws13, device=dev, dtype=dtype),
        torch.empty(ws2, device=dev, dtype=dtype),
        None,
        False,
    )

    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 2e-2, f"relative L2 error {rel:.4f}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["random", *PARTIAL_SUM_CASES])
@pytest.mark.parametrize("K", [512, 4096])
# 1 and 4 are the scalar tiles, 32 and 64 the WMMA ones.
@pytest.mark.parametrize("block_size_m", [1, 4, 32, 64])
def test_moe_mxfp4_gemm_matches_dequant_reference(block_size_m, K, case, dtype):
    """One MoE GEMM per kernel variant against the fp32 dequantized weights,
    including partial sums past the fp16 range."""
    torch.manual_seed(0)
    dev = "cuda"
    M, N = 64, 128
    if case == "random":
        w_packed = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
        scale_e8m0 = torch.randint(
            124, 131, (1, N, K // 32), dtype=torch.uint8, device=dev
        )
        x = torch.randn(M, K, dtype=dtype, device=dev) * 0.1
    else:
        w_packed, scale_e8m0 = _partial_sum_weights((1,), N, K, case, dev)
        x = torch.full((M, K), 256.0, dtype=dtype, device=dev)
    b_q, b_scale = repack_experts_rdna3(w_packed, scale_e8m0, deinterleave=False)
    topk_ids = torch.zeros(M, 1, dtype=torch.int32, device=dev)
    sti, eid, ntp = moe_align_block_size(topk_ids, block_size_m, 1)

    out = torch.zeros(M, N, dtype=dtype, device=dev)
    torch.ops._rocm_C.moe_mxfp4_gemm_rdna3(
        x,
        out,
        b_q,
        b_scale,
        torch.empty(0, device=dev),
        sti,
        eid,
        ntp,
        1,
        block_size_m,
        False,
        0,
        None,
    )
    _assert_within_rounding(out, x, _dequant_ref(w_packed[0], scale_e8m0[0]))


@pytest.mark.parametrize("M", [1, 64])
def test_rdna3_mxfp4_router_weight_on_input_applied_once(M, workspace_init):
    """Llama 4 style top-1 routing with `apply_router_weight_on_input`: through
    the modular kernel, the router weight must scale the input exactly once."""
    E, K, N = 8, 256, 128
    dtype = torch.bfloat16
    dev = "cuda"
    torch.manual_seed(0)
    experts, b_q13, b_q2, reference = _make_mxfp4_moe(
        E, K, N, 1, MoEActivation.SILU, False, dtype, dev
    )
    kernel = FusedMoEKernel(
        maybe_make_prepare_finalize(
            moe=experts.moe_config,
            quant_config=experts.quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        experts,
    )

    x = torch.randn(M, K, device=dev, dtype=dtype)
    topk_ids = torch.randint(0, E, (M, 1), device=dev, dtype=torch.int32)
    topk_weights = torch.full((M, 1), 0.5, device=dev)
    out = kernel.apply(
        x,
        b_q13,
        b_q2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=E,
        expert_map=None,
        apply_router_weight_on_input=True,
    )

    ref = reference(x, topk_weights, topk_ids, weight_on_input=True)
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 2e-2, f"relative L2 error {rel:.4f}"
