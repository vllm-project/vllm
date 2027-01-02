# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 Gemma add-RMSNorm + input quant vs the unfused production chain
(flashinfer gemma norm, then static/per-token/group FP8, INT8, NVFP4, or MXFP8
quantization), plus the unquantized `gemma_add_rms_norm` (pre-SM80 fallback)
vs a naive fp32 reference."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    ScaleLayout,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kMxfp8Dynamic,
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
@pytest.mark.parametrize(
    "key, layout",
    [
        pytest.param(kFp8StaticTensorSym, None, id="fp8"),
        pytest.param(kFp8DynamicTokenSym, None, id="fp8_token"),
        pytest.param(kNvfp4Dynamic, None, id="nvfp4"),
        pytest.param(kNvfp4Dynamic, ScaleLayout.ROW_MAJOR, id="nvfp4_row_major_sf"),
        pytest.param(kMxfp8Dynamic, None, id="mxfp8"),
        pytest.param(kMxfp8Dynamic, ScaleLayout.ROW_MAJOR, id="mxfp8_row_major_sf"),
        pytest.param(kInt8DynamicTokenSym, None, id="int8_token"),
    ],
)
@pytest.mark.parametrize("has_residual", [True, False])
@torch.inference_mode()
def test_gemma_add_rms_norm_quant_matches_chain(
    H: int,
    num_tokens: int,
    key: QuantKey,
    layout: ScaleLayout | None,
    has_residual: bool,
):
    from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    nvfp4 = key == kNvfp4Dynamic
    mxfp8 = key == kMxfp8Dynamic
    swizzled = layout is None
    int8 = key == kInt8DynamicTokenSym
    if nvfp4 and not current_platform.has_device_capability(100):
        pytest.skip("scaled_fp4_quant reference needs SM100+")
    if mxfp8 and H % 128 != 0:
        pytest.skip("mxfp8 requires H % 128 == 0")
    per_token = key in (kFp8DynamicTokenSym, kInt8DynamicTokenSym)
    codes = (lambda t: t.int()) if int8 else _fp8_codes
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    # Checkpoint-like Gemma weights: (1 + w) from ~0 (w near -1) to 3.5.
    w = (torch.rand(H, generator=g, device="cuda") * 3.5 - 1.0).bfloat16()
    w[:64] = -0.99609375
    x = torch.randn(num_tokens, H, generator=g, device="cuda").bfloat16()
    residual = (torch.randn(num_tokens, H, generator=g, device="cuda") * 4).bfloat16()
    residual[:, 7] *= 50  # outlier channel
    scale = None
    if nvfp4:
        scale = torch.tensor([1 / 0.0013], device="cuda")
    elif key == kFp8StaticTensorSym:
        scale = torch.tensor([0.11], device="cuda")

    ref_res = residual.clone()
    if has_residual:
        ref_y = x.clone()
        gemma_fused_add_rmsnorm(ref_y, ref_res, w, 1e-6)
    else:
        ref_y = gemma_rmsnorm(x, w, 1e-6)

    x_in = x.clone()
    res = residual.clone()
    q, sf, y = gemma_add_rms_norm_quant(
        x_in,
        res if has_residual else None,
        w,
        1e-6,
        scale,
        key,
        write_y=True,
        scale_layout=layout,
    )

    torch.testing.assert_close(x_in, x, rtol=0, atol=0)
    torch.testing.assert_close(res, ref_res, rtol=0, atol=0)
    # The fp32 sum of squares is reduced in a different order; rare 1-ulp
    # differences of the bf16 output are expected.
    assert (y != ref_y).float().mean().item() <= 1e-4
    torch.testing.assert_close(y, ref_y, rtol=2**-7, atol=0)

    if mxfp8:
        # Quantize the validated `y` so rare 1-ulp bf16 flips near a pow2
        # boundary do not shift the whole 32-wide block's E8M0 exponent.
        ref_q, ref_sf = mxfp8_e4m3_quantize(y, is_sf_swizzled_layout=swizzled)
        assert sf.is_contiguous()
        assert torch.equal(sf, ref_sf)
        assert torch.equal(_fp8_codes(q), _fp8_codes(ref_q))
        return

    if nvfp4:
        ref_q, ref_sf = ops.scaled_fp4_quant(
            ref_y, scale, is_sf_swizzled_layout=swizzled
        )
        dist = (_fp4_codes(q) - _fp4_codes(ref_q.view(torch.uint8))).abs()
        if swizzled:
            sf_mismatch = _swizzled_sf_rows(sf, num_tokens, H) != _swizzled_sf_rows(
                ref_sf, num_tokens, H
            )
        else:
            assert sf.shape == (num_tokens, H // 16) and sf.is_contiguous()
            sf_mismatch = sf.view(torch.uint8) != ref_sf.view(torch.uint8)
        assert sf_mismatch.float().mean().item() <= 1e-4
    elif per_token:
        if int8:
            ref_q, ref_sf, _ = ops.scaled_int8_quant(ref_y, None, None, symmetric=True)
        else:
            ref_q, ref_sf = ops.scaled_fp8_quant(ref_y, use_per_token_if_dynamic=True)
        # Rows whose normed values match the chain get the same scale and codes.
        same_row = (y == ref_y).all(dim=-1)
        assert (sf[same_row] == ref_sf[same_row]).all()
        dist = (codes(q) - codes(ref_q)).abs()
        assert (dist[same_row] == 0).all()
    else:
        ref_q, _ = ops.scaled_fp8_quant(ref_y, scale, group_shape=(-1, -1))
        assert sf is scale
        dist = (codes(q) - codes(ref_q)).abs()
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


@torch.inference_mode()
def test_gemma_add_rms_norm_quant_num_tokens_compiles_nothing():
    """A launch config compiles once: not again for one token, nor for a token
    count that is (or is not) a multiple of 16. Serving reaches the latter
    first in a step above the largest CUDA graph size, after the warmup."""
    from vllm.models.qwen3_5.nvidia.ops import fused_norm_quant

    def num_compiled() -> int:
        kernel = fused_norm_quant._gemma_add_rms_norm_quant_kernel
        return sum(len(cache[0]) for cache in kernel.device_caches.values())

    def run(num_tokens: int) -> None:
        x = torch.zeros((num_tokens, 2048), dtype=torch.bfloat16, device="cuda")
        fused_norm_quant.gemma_add_rms_norm_quant(
            x, x.clone(), x[0].clone(), 1e-6, None, kFp8Dynamic128Sym
        )

    # (first token count, others) of each launch config: 16 warps with the
    # early trigger, 16 warps, 8 warps.
    for first, others in ((2, (1, 16, 17)), (384, (129, 383)), (1024, (385, 1025))):
        run(first)
        compiled = num_compiled()
        for num_tokens in others:
            run(num_tokens)
        assert num_compiled() == compiled


def test_gemma_add_rms_norm_int8_token_edge_cases():
    """All-zero rows produce zero codes/scales (no NaN) and M=0 succeeds."""
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    w = torch.zeros(2048, dtype=torch.bfloat16, device="cuda")
    q, sf, y = gemma_add_rms_norm_quant(
        torch.zeros(4, 2048, dtype=torch.bfloat16, device="cuda"),
        None,
        w,
        1e-6,
        None,
        kInt8DynamicTokenSym,
        write_y=True,
    )
    assert not torch.isnan(sf).any() and (sf == 0).all() and (q == 0).all()
    assert y is not None and (y == 0).all()

    q0, sf0, _ = gemma_add_rms_norm_quant(
        torch.empty(0, 2048, dtype=torch.bfloat16, device="cuda"),
        None,
        w,
        1e-6,
        None,
        kInt8DynamicTokenSym,
    )
    assert q0.shape == (0, 2048) and q0.dtype == torch.int8
    assert sf0.shape == (0, 1) and sf0.dtype == torch.float32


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


# Qwen/Qwen3.5-0.8B and Qwen3.5-2B/35B-A3B hidden sizes.
@pytest.mark.parametrize("H", [1024, 2048])
@pytest.mark.parametrize("use_flashinfer", [False, True], ids=["triton", "flashinfer"])
@pytest.mark.parametrize("has_residual", [True, False])
@torch.inference_mode()
def test_qwen3_5_rms_norm_batch_invariant(
    monkeypatch: pytest.MonkeyPatch, H: int, use_flashinfer: bool, has_residual: bool
):
    # A row normed alone or with others gets the same bits, on both paths.
    import vllm.envs as envs
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm
    from vllm.utils.flashinfer import has_flashinfer

    if use_flashinfer and not (
        current_platform.has_device_capability(80) and has_flashinfer()
    ):
        pytest.skip("FlashInfer norm kernels need SM80+ and FlashInfer")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)

    norm = Qwen3_5RMSNorm(H)
    norm.use_flashinfer = use_flashinfer
    g = torch.Generator(device="cuda").manual_seed(0)
    norm.weight.data = torch.rand(H, generator=g, device="cuda").bfloat16()
    num_tokens = 2048
    x = torch.randn(num_tokens, H, generator=g, device="cuda").bfloat16()
    residual = (torch.randn(num_tokens, H, generator=g, device="cuda") * 4).bfloat16()

    def run(start: int, end: int) -> torch.Tensor:  # both update inputs in place
        x_in = x[start:end].clone()
        if not has_residual:
            return norm(x_in)
        return norm(x_in, residual[start:end].clone())[0]

    # All rows in one call vs slices on both sides of the 16-warp limit (384).
    bounds = [0, 1, 8, 392, num_tokens]
    sliced = torch.cat([run(a, b) for a, b in zip(bounds, bounds[1:])])
    torch.testing.assert_close(sliced, run(0, num_tokens), rtol=0, atol=0)
