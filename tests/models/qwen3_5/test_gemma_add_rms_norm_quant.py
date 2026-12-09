# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 Gemma add-RMSNorm + input quant vs the unfused production chain
(flashinfer gemma norm, then static or per-token scaled_fp8_quant /
scaled_int8_quant / scaled_fp4_quant), plus the unquantized `gemma_add_rms_norm`
(pre-SM80 fallback) vs a naive fp32 reference."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")

# Partial and multiple 128-row scale tiles, both sides of the num_warps
# switches (128 for NVFP4, 384 for FP8/INT8); 1 and 7 are decode sizes.
NUM_TOKENS = [1, 7, 128, 129, 384, 385]


def _fp8_codes(q: torch.Tensor) -> torch.Tensor:
    """Sign-magnitude e4m3 bytes -> ordered ints (+0 == -0)."""
    b = q.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 0x7F), b)


def _fp4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 nibbles (low first) -> ordered ints (+0 == -0)."""
    c = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).int()
    return torch.where(c >= 8, -(c & 7), c)


def _swizzled_sf_rows(sf: torch.Tensor, m: int, h: int) -> torch.Tensor:
    """(m, h // 16) view of a 128x4-swizzled NVFP4 scale tensor."""
    r = torch.arange(m, device=sf.device)[:, None]
    k = torch.arange(h // 16, device=sf.device)[None, :]
    num_k_tiles = (h // 16 + 3) // 4
    off = (
        ((r >> 7) * num_k_tiles + (k >> 2)) * 512
        + (r & 31) * 16
        + ((r >> 5) & 3) * 4
        + (k & 3)
    )
    return sf.view(torch.uint8).flatten()[off]


# 5120: a production hidden size; 2112: not a power of 2 (33 64-wide scale tiles).
@pytest.mark.parametrize("H", [5120, 2112])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.skipif(
    not current_platform.has_device_capability(100),
    reason="fused Gemma norm + FP8/NVFP4 quant targets SM100+",
)
@pytest.mark.parametrize(
    "key",
    [kFp8StaticTensorSym, kFp8DynamicTokenSym, kNvfp4Dynamic],
    ids=["fp8", "fp8_token", "nvfp4"],
)
@pytest.mark.parametrize("has_residual", [True, False])
@torch.inference_mode()
def test_gemma_add_rms_norm_quant_matches_chain(
    H: int, num_tokens: int, key: QuantKey, has_residual: bool
):
    from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    nvfp4 = key == kNvfp4Dynamic
    per_token = key == kFp8DynamicTokenSym
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    # Checkpoint-like Gemma weights: (1 + w) from ~0 (w near -1) to 3.5.
    w = (torch.rand(H, generator=g, device="cuda") * 3.5 - 1.0).bfloat16()
    w[:64] = -0.99609375
    x = torch.randn(num_tokens, H, generator=g, device="cuda").bfloat16()
    residual = (torch.randn(num_tokens, H, generator=g, device="cuda") * 4).bfloat16()
    residual[:, 7] *= 50  # outlier channel
    # FP8: static input scale, or None for per-token. NVFP4: global scale
    # (input_global_scale_inv).
    scale = None if per_token else torch.tensor([1 / 0.0013 if nvfp4 else 0.11]).cuda()

    ref_res = residual.clone()
    if has_residual:
        ref_y = x.clone()
        gemma_fused_add_rmsnorm(ref_y, ref_res, w, 1e-6)
    else:
        ref_y = gemma_rmsnorm(x, w, 1e-6)
    if nvfp4:
        ref_q, ref_sf = ops.scaled_fp4_quant(
            ref_y, scale, True, backend="flashinfer-cutedsl"
        )
    elif per_token:
        ref_q, ref_sf = ops.scaled_fp8_quant(ref_y, use_per_token_if_dynamic=True)
    else:
        ref_q, _ = ops.scaled_fp8_quant(ref_y, scale, group_shape=(-1, -1))

    x_in = x.clone()
    res = residual.clone()
    q, sf, y = gemma_add_rms_norm_quant(
        x_in, res if has_residual else None, w, 1e-6, scale, key, write_y=True
    )

    torch.testing.assert_close(x_in, x, rtol=0, atol=0)
    torch.testing.assert_close(res, ref_res, rtol=0, atol=0)
    # The fp32 sum of squares is reduced in a different order; rare 1-ulp
    # differences of the bf16 output are expected.
    assert (y != ref_y).float().mean().item() <= 1e-4
    torch.testing.assert_close(y, ref_y, rtol=2**-7, atol=0)

    if nvfp4:
        dist = (_fp4_codes(q) - _fp4_codes(ref_q.view(torch.uint8))).abs()
        sf_mismatch = _swizzled_sf_rows(sf, num_tokens, H) != _swizzled_sf_rows(
            ref_sf, num_tokens, H
        )
        assert sf_mismatch.float().mean().item() <= 1e-4
    elif per_token:
        # Rows whose normed values match the chain get the same scale and codes.
        same_row = (y == ref_y).all(dim=-1)
        assert (sf[same_row] == ref_sf[same_row]).all()
        dist = (_fp8_codes(q) - _fp8_codes(ref_q)).abs()
        assert (dist[same_row] == 0).all()
    else:
        assert sf is scale
        dist = (_fp8_codes(q) - _fp8_codes(ref_q)).abs()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 1e-4


# 2048 / 4096: Qwen3.6-35B-A3B / Qwen3.5-397B-A17B hidden sizes; 5120: not a
# power of 2 (40 groups of 128).
@pytest.mark.parametrize("H", [2048, 4096, 5120])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("has_residual", [True, False])
def test_gemma_add_rms_norm_group128_quant_matches_chain(
    H: int, num_tokens: int, has_residual: bool
):
    """Block-FP8 checkpoints: dynamic per-token-group-128 FP8 with column-major
    scales, as per_token_group_quant_fp8 writes them for the CUTLASS kernel."""
    from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    w = (torch.rand(H, generator=g, device="cuda") * 3.5 - 1.0).bfloat16()
    w[:64] = -0.99609375
    x = torch.randn(num_tokens, H, generator=g, device="cuda").bfloat16()
    residual = (torch.randn(num_tokens, H, generator=g, device="cuda") * 4).bfloat16()
    residual[:, 7] *= 50  # outlier channel: one group with a large scale

    ref_res = residual.clone()
    if has_residual:
        ref_y = x.clone()
        gemma_fused_add_rmsnorm(ref_y, ref_res, w, 1e-6)
    else:
        ref_y = gemma_rmsnorm(x, w, 1e-6)
    # Plain fp32 scales (no UE8M0 rounding), as the CUTLASS block-FP8 kernel's
    # own input quant (QuantFP8(..., use_ue8m0=False)) computes them.
    ref_q, ref_sf = per_token_group_quant_fp8(
        ref_y, group_size=128, column_major_scales=True, use_ue8m0=False
    )

    x_in = x.clone()
    res = residual.clone()
    q, sf, y = gemma_add_rms_norm_quant(
        x_in, res if has_residual else None, w, 1e-6, None, kFp8Dynamic128Sym, True
    )

    torch.testing.assert_close(x_in, x, rtol=0, atol=0)
    torch.testing.assert_close(res, ref_res, rtol=0, atol=0)
    assert (y != ref_y).float().mean().item() <= 1e-4
    torch.testing.assert_close(y, ref_y, rtol=2**-7, atol=0)

    # Layout: (M, H // 128) fp32, column-major.
    assert sf.shape == (num_tokens, H // 128) and sf.dtype == torch.float32
    assert sf.stride() == (1, num_tokens)

    # Quant arithmetic: identical to the standalone kernel on the same input.
    own_q, own_sf = per_token_group_quant_fp8(
        y, group_size=128, column_major_scales=True, use_ue8m0=False
    )
    torch.testing.assert_close(sf, own_sf, rtol=0, atol=0)
    assert (_fp8_codes(q) == _fp8_codes(own_q)).all()

    # Against the unfused chain: groups whose normed values match get the same
    # scale and codes; elsewhere codes differ by at most one step.
    same_group = (y == ref_y).view(num_tokens, H // 128, 128).all(dim=-1)
    assert (sf[same_group] == ref_sf[same_group]).all()
    dist = (_fp8_codes(q) - _fp8_codes(ref_q)).abs()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 1e-4


@pytest.mark.skipif(
    not current_platform.has_device_capability(80),
    reason="FlashInfer Gemma RMSNorm reference requires SM80+",
)
@pytest.mark.parametrize("H", [2048, 4096, 5120])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_residual", [True, False])
@torch.inference_mode()
def test_gemma_add_rms_norm_int8_token_quant_matches_chain(
    H: int, num_tokens: int, dtype: torch.dtype, has_residual: bool
):
    """W8A8 INT8 checkpoints: dynamic per-token symmetric INT8 matching
    gemma_(fused_add_)rmsnorm + ops.scaled_int8_quant for BF16 and FP16."""
    from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    w = (torch.rand(H, generator=g, device="cuda") * 3.5 - 1.0).to(dtype)
    w[:64] = -0.99609375
    x = torch.randn(num_tokens, H, generator=g, device="cuda").to(dtype)
    residual = (torch.randn(num_tokens, H, generator=g, device="cuda") * 4).to(dtype)
    residual[:, 7] *= 50  # outlier channel

    ref_res = residual.clone()
    if has_residual:
        ref_y = x.clone()
        gemma_fused_add_rmsnorm(ref_y, ref_res, w, 1e-6)
    else:
        ref_y = gemma_rmsnorm(x, w, 1e-6)
    ref_q, ref_sf, _ = ops.scaled_int8_quant(ref_y, None, None, symmetric=True)

    x_in = x.clone()
    res = residual.clone()
    q, sf, y = gemma_add_rms_norm_quant(
        x_in, res if has_residual else None, w, 1e-6, None, kInt8DynamicTokenSym, True
    )

    torch.testing.assert_close(x_in, x, rtol=0, atol=0)
    torch.testing.assert_close(res, ref_res, rtol=0, atol=0)
    assert (y != ref_y).float().mean().item() <= 1e-4
    rtol = 2**-10 if dtype == torch.float16 else 2**-7
    torch.testing.assert_close(y, ref_y, rtol=rtol, atol=0)

    assert q.shape == (num_tokens, H) and q.dtype == torch.int8
    assert sf.shape == (num_tokens, 1) and sf.dtype == torch.float32

    # Quant arithmetic: identical to ops.scaled_int8_quant on the same normed y.
    own_q, own_sf, _ = ops.scaled_int8_quant(y, None, None, symmetric=True)
    torch.testing.assert_close(sf, own_sf, rtol=0, atol=0)
    assert (q == own_q).all()

    # Against the unfused chain: rows with identical normed values match exactly.
    same_row = (y == ref_y).all(dim=-1)
    assert (sf[same_row] == ref_sf[same_row]).all()
    dist = (q.int() - ref_q.int()).abs()
    assert (dist[same_row] == 0).all()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 1e-4


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gemma_add_rms_norm_int8_token_edge_cases(dtype: torch.dtype):
    """All-zero rows produce zero codes/scales (no NaN) and M=0 succeeds."""
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    w = torch.zeros(2048, dtype=dtype, device="cuda")
    x_zero = torch.zeros(4, 2048, dtype=dtype, device="cuda")
    q, sf, y = gemma_add_rms_norm_quant(
        x_zero, None, w, 1e-6, None, kInt8DynamicTokenSym, write_y=True
    )
    assert not torch.isnan(sf).any()
    assert (sf == 0).all()
    assert (q == 0).all()
    assert y is not None and (y == 0).all()

    x_empty = torch.empty(0, 2048, dtype=dtype, device="cuda")
    q_empty, sf_empty, _ = gemma_add_rms_norm_quant(
        x_empty, None, w, 1e-6, None, kInt8DynamicTokenSym
    )
    assert q_empty.shape == (0, 2048) and q_empty.dtype == torch.int8
    assert sf_empty.shape == (0, 1) and sf_empty.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(16, 2048), (2, 8, 2048)])
@torch.inference_mode()
def test_cutlass_int8_linear_quantized_activation(
    dtype: torch.dtype, shape: tuple[int, ...]
):
    """CutlassInt8LinearKernel consumes pre-quantized kInt8DynamicTokenSym
    activations and matches the unquantized input path bitwise."""
    from vllm.model_executor.kernels.linear import (
        CutlassInt8LinearKernel,
        init_int8_linear_kernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        expose_input_quant_key,
        get_input_quant_key,
    )

    K = shape[-1]
    N = 512
    kernel = init_int8_linear_kernel(
        is_channelwise=True,
        is_static_input_scheme=False,
        input_symmetric=True,
        module_name="TestInt8Linear",
        is_fused_module=False,
    )
    if not isinstance(kernel, CutlassInt8LinearKernel):
        pytest.skip("CutlassInt8LinearKernel not selected on this device")

    layer = torch.nn.Module()
    layer.logical_widths = [N]
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.randint(-127, 127, (N, K), dtype=torch.int8, device="cuda"),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(
            (torch.rand(N, 1, dtype=torch.float32, device="cuda") * 0.05 + 0.01),
            requires_grad=False,
        ),
    )
    layer.register_parameter("input_scale", None)
    layer.register_parameter("input_zero_point", None)
    layer.register_parameter("azp_adj", None)
    expose_input_quant_key(layer, kernel)
    assert get_input_quant_key(layer) == kInt8DynamicTokenSym

    kernel.process_weights_after_loading(layer)

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(shape, generator=g, dtype=dtype, device="cuda")
    bias = torch.randn(N, generator=g, dtype=dtype, device="cuda")

    ref_out = kernel.apply_weights(layer, x, bias=bias)

    x_q, x_s, _ = ops.scaled_int8_quant(x.reshape(-1, K), None, None, symmetric=True)
    qa = QuantizedActivation(
        data=x_q.view(shape),
        scale=x_s.view(*shape[:-1], 1),
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kInt8DynamicTokenSym,
    )
    fused_out = kernel.apply_weights(layer, qa, bias=bias)
    torch.testing.assert_close(fused_out, ref_out, rtol=0, atol=0)


# 2048: Qwen3.5-2B/35B-A3B hidden size; 2056: not a multiple of 16, to
# exercise the column mask (every production hidden size is).
@pytest.mark.parametrize("H", [2048, 2056])
# Decode sizes, and both sides of the num_warps switch (384).
@pytest.mark.parametrize("num_tokens", [1, 7, 384, 385])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_residual", [True, False])
@torch.inference_mode()
def test_gemma_add_rms_norm_correctness(
    H: int, num_tokens: int, dtype: torch.dtype, has_residual: bool
):
    """The unquantized kernel (pre-SM80 fallback) vs a naive fp32 reference."""
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import gemma_add_rms_norm

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    w = (torch.rand(H, generator=g, device="cuda") * 3.5 - 1.0).to(dtype)
    w[:64] = -0.99609375
    x = torch.randn(num_tokens, H, generator=g, device="cuda").to(dtype)
    residual = (torch.randn(num_tokens, H, generator=g, device="cuda") * 4).to(dtype)
    residual[:, 7] *= 50  # outlier channel

    summed = x.float() + residual.float() if has_residual else x.float()
    var = summed.pow(2).mean(dim=-1, keepdim=True)
    ref_y = (summed * torch.rsqrt(var + 1e-6) * (1.0 + w.float())).to(dtype)

    x_in = x.clone()
    res = residual.clone()
    y = gemma_add_rms_norm(x_in, res if has_residual else None, w, 1e-6)

    torch.testing.assert_close(x_in, x, rtol=0, atol=0)
    if has_residual:
        # The residual update is an fp32 add rounded once, bitwise-exact.
        torch.testing.assert_close(res, summed.to(dtype), rtol=0, atol=0)
    # House kernel-test tolerances; the kernel differs from the fp32
    # reference only by reduction-order rounding (1-ulp output flips).
    tol = {"atol": 1e-3, "rtol": 1e-3 if dtype == torch.float16 else 1.6e-2}
    torch.testing.assert_close(y, ref_y, **tol)
