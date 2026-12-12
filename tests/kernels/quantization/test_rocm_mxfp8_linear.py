# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native CDNA4 MXFP8 linear (`RocmDotScaledMxfp8LinearKernel`), plus
`AiterTritonMxfp8LinearKernel` on the same reference test for its tuned shapes.

DeepSeek V4.1 routes every attention linear through this kernel. It used to
carry two BF16-dequantize workarounds on ROCm (one for all `.attn.` linears,
one for the row-parallel `wo_b`, whose comment blamed NaNs at small token
counts). These tests pin the two properties those workarounds stood in for --
finite output and MXFP8-level accuracy -- across the V4.1 attention shapes at
TP=4 and the small token counts decode actually runs.

They also cover the tiny-M fused quant+GEMM fastpath of
`rocm_mxfp8_block32_gemm_quant` (at M <= 8 the activation quant runs inside
the packed GEMM's K loop): bit-exactness with the stock two-launch
`mxfp8_e4m3_quantize` + `rocm_mxfp8_block32_gemm` path at the serving
shapes and under CUDA-graph capture/replay, agreement with a high-precision
QDQ fp32 reference, and bit-identical fallbacks for ineligible inputs.
"""

import copy

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
    _mxfp8_e4m3_quantize_triton,
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not current_platform.supports_mx(),
    reason="native MX linear requires CDNA4 (gfx95x)",
)

from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (  # noqa: E402
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import (  # noqa: E402
    rocm_mxfp8_block32_gemm,
    rocm_mxfp8_block32_gemm_quant,
)
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (  # noqa: E402
    RocmDotScaledMxfp8LinearKernel,
)

# (name, N, K) for the DeepSeek V4.1 attention linears at tensor_parallel=4:
# fused wq_a|wkv is replicated, wq_b/wo_a are column-parallel, wo_b is
# row-parallel (so K, not N, is sharded).
V41_ATTN_SHAPES = [
    ("fused_wqa_wkv", 1280 + 512, 5120),
    ("wq_b", 64 * 512 // 4, 1280),
    ("wo_a", 8 * 1024 // 4, 4096),
    ("wo_b", 5120, 8192 // 4),
]

M31_TP4_SHAPES = [
    ("fused_qkv", 2560, 6144),
    ("o_proj", 6144, 2048),
    ("shared_gate_up", 1536, 6144),
    ("shared_down", 6144, 768),
]
M31_TP2_SHAPES = [
    ("tp2_fused_qkv", 4992, 6144),
    ("tp2_dense_gate_up", 12288, 6144),
]


def _make_layer(n: int, k: int, device: str) -> torch.nn.Module:
    weight_bf16 = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05
    weight, weight_scale = _mxfp8_e4m3_quantize_torch(weight_bf16)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    return layer


@pytest.mark.parametrize(
    "n,k,tiles",
    [
        (
            2560,
            6144,
            {
                16: (16, 16, 1024, 2, 3),
                32: (32, 16, 1024, 2, 3),
                48: (16, 16, 1024, 2, 2),
                96: (32, 32, 512, 2, 3),
                192: (64, 32, 512, 2, 3),
                256: (64, 64, 512, 4, 2),
            },
        ),
        (
            6144,
            2048,
            {
                16: (16, 32, 512, 2, 3),
                32: (32, 32, 512, 2, 3),
                64: (64, 32, 512, 2, 3),
                128: (64, 64, 512, 4, 2),
                256: (128, 64, 256, 8, 3),
            },
        ),
        (
            1536,
            6144,
            {
                32: (16, 16, 1024, 2, 3),
                64: (32, 16, 1024, 2, 3),
                80: (16, 16, 1024, 2, 2),
                160: (32, 32, 512, 2, 3),
                256: (64, 32, 512, 2, 3),
            },
        ),
        (
            6144,
            768,
            {
                16: (16, 16, 256, 2, 3),
                32: (32, 16, 256, 2, 3),
                64: (64, 32, 256, 4, 3),
                128: (64, 64, 256, 4, 3),
                256: (128, 64, 256, 8, 3),
            },
        ),
        (
            4992,
            6144,
            {
                16: None,
                32: (32, 32, 512, 2, 3),
                64: (64, 32, 512, 2, 3),
                128: (64, 64, 512, 4, 2),
                192: None,
                256: (64, 64, 256, 4, 2),
            },
        ),
        (
            12288,
            6144,
            {
                16: None,
                32: (32, 16, 512, 2, 2),
                64: (64, 64, 512, 4, 2),
                192: (64, 64, 256, 4, 2),
                256: (64, 64, 512, 4, 2),
            },
        ),
    ],
)
def test_rocm_mxfp8_linear_selects_m31_tiles(n, k, tiles):
    """The gfx950 tuning is shape-scoped: each tile covers M up to its key
    (and past the previous key); None, and M beyond 256, use the generic selection."""
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("MiniMax-M3.1 tuning requires gfx950")
    lo = 1
    for max_m, tile in tiles.items():
        for num_tokens in (lo, max_m):
            if tile is None:
                assert rocm_native._select_m31_cfg(num_tokens, n, k) is None
            else:
                assert rocm_native._select_cfg(num_tokens, n, k) == tile
        lo = max_m + 1
    assert rocm_native._select_m31_cfg(257, n, k) is None


@pytest.mark.parametrize(
    "n,k",
    [
        (2560, 6144),
        (2304, 6144),
        (6144, 2048),
        (1536, 6144),
        (6144, 768),
        (6144, 6144),
        (6144, 3072),
        (4992, 6144),
        (12288, 6144),
    ],
)
def test_rocm_mxfp8_linear_m31_tiles_are_valid(n, k):
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    for _, tile in rocm_native._M31_TILES[(n, k)]:
        if tile is not None:
            assert k % tile[2] == 0, "the K loop is unmasked"


@pytest.mark.parametrize(
    "n,k,fallback",
    [
        (2560, 6144, (16, 16, 1024, 2, 2)),
        (1536, 6144, (16, 16, 1024, 2, 2)),
        (6144, 768, (16, 32, 256, 4, 3)),
    ],
)
def test_rocm_mxfp8_linear_preserves_non_cdna4_tiles(monkeypatch, n, k, fallback):
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    monkeypatch.setattr(rocm_native, "_ON_CDNA4", False)
    for num_tokens in (1, 8, 16, 17):
        assert rocm_native._select_cfg(num_tokens, n, k) == fallback


M31_TP1_SHAPES = [
    ("fused_qkv", 9856, 6144),
    ("o_proj", 6144, 8192),
    ("dense_gate_up", 24576, 6144),
    ("dense_down", 6144, 12288),
    ("shared_gate_up", 6144, 6144),
    ("shared_down", 6144, 3072),
]

_WIDE_PREFILL_TILE = (256, 256, 128, 4, 2)


@pytest.mark.parametrize(
    "num_tokens,n,k,num_cus,wide",
    [
        (16384, 9856, 6144, 256, True),
        (8192, 6144, 8192, 256, True),
        (2048, 24576, 6144, 256, True),
        (8192, 6144, 3072, 256, True),
        (4096, 9856, 6144, 256, True),
        (16384, 2560, 6144, 256, True),
        (9349, 1536, 6144, 256, True),
        (6144, 6144, 6144, 256, False),
        (2048, 9856, 6144, 256, False),
        (5041, 9856, 6144, 256, False),
        (16384, 1536, 6144, 256, False),
        # N <= 1024 and short K keep their own tiles.
        (16384, 1024, 6144, 256, False),
        (16384, 6144, 768, 256, False),
        # M <= 1024 is untouched.
        (1024, 24576, 6144, 256, False),
        (64, 24576, 6144, 256, False),
        # The waves follow the device's CU count.
        (6144, 6144, 6144, 128, True),
        (8192, 4992, 6144, 256, True),
        (8192, 4992, 6144, 304, False),
    ],
)
def test_rocm_mxfp8_linear_wide_prefill_tile_follows_cu_waves(
    monkeypatch, num_tokens, n, k, num_cus, wide
):
    """The 256x256x128 tile is taken exactly when the 128x128 grid needs at
    least 10/3 as many CU waves as the 256x256 one."""
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    monkeypatch.setattr(rocm_native, "_ON_GFX950", True)
    monkeypatch.setattr(rocm_native, "num_compute_units", lambda: num_cus)
    cfg = rocm_native._select_cfg(num_tokens, n, k)
    assert (cfg == _WIDE_PREFILL_TILE) is wide, cfg
    assert k % cfg[2] == 0, "the K loop is unmasked"


def test_rocm_mxfp8_linear_wide_prefill_tile_is_gfx950_only(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    monkeypatch.setattr(rocm_native, "_ON_GFX950", False)
    for _, n, k in M31_TP1_SHAPES:
        for num_tokens in (2048, 8192, 16384):
            assert rocm_native._select_cfg(num_tokens, n, k) != _WIDE_PREFILL_TILE


@pytest.mark.parametrize("name,n,k", M31_TP1_SHAPES, ids=lambda v: str(v))
@torch.inference_mode()
def test_rocm_mxfp8_linear_wide_prefill_tile_matches_dequant_reference(name, n, k):
    """A full 16384-token prefill chunk on the 256x256x128 tile matches an
    exact MXFP8 GEMM of the same inputs."""
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the wide prefill tile is gfx950-only")
    num_tokens = 16384
    assert rocm_native._select_cfg(num_tokens, n, k) == _WIDE_PREFILL_TILE
    torch.manual_seed(0)
    layer = _make_layer(n, k, "cuda")
    kernel = RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16) * 0.5
    out = kernel.apply_weights(layer, x)

    assert out.shape == (num_tokens, n)
    assert torch.isfinite(out).all(), f"{name}: non-finite output"
    x_q, x_scale = mxfp8_e4m3_quantize(x)
    expected = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale).float().T
    )
    rel = (out.float() - expected).norm() / expected.norm()
    assert rel < 5e-3, f"{name}: relative error {rel:.4f}"


def _kernel_cls(backend: str, n: int, k: int) -> type:
    """The MXFP8 linear kernel for `backend`; skips when AITER can't run it."""
    if backend == "rocm_native":
        from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
            RocmDotScaledMxfp8LinearKernel,
        )

        return RocmDotScaledMxfp8LinearKernel

    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterTritonMxfp8LinearKernel,
    )

    if not is_aiter_found_and_supported():
        pytest.skip("AITER is not available")
    if not rocm_aiter_ops.is_triton_gemm_afp8wfp8_tuned(n, k):
        pytest.skip(f"AITER has no tuned MXFP8 config for N={n}, K={k}")
    return AiterTritonMxfp8LinearKernel


@pytest.fixture
def aiter_enabled(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops

    with monkeypatch.context() as context:
        context.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
        yield
    rocm_aiter_ops.refresh_env_variables()


# Short-K shapes for the gfx950 short-K large-prefill tile: a partial N tile with
# K divisible by 128 but not 256, and a whole-tile N.
SHORT_K_SHAPES = [("partial_n_k896", 1153, 896), ("short_k512", 3584, 512)]


@pytest.mark.usefixtures("aiter_enabled")
@pytest.mark.parametrize("backend", ["rocm_native", "aiter"])
@pytest.mark.parametrize(
    "name,n,k",
    V41_ATTN_SHAPES + M31_TP4_SHAPES + M31_TP2_SHAPES + SHORT_K_SHAPES,
    ids=lambda v: str(v),
)
# 1025/3940/4097 leave partial M tiles on the gfx950 short-K large-prefill path.
@pytest.mark.parametrize(
    "num_tokens",
    [1, 2, 7, 8, 16, 31, 32, 48, 96, 128, 256, 1024, 1025, 3940, 4096, 4097],
)
@torch.inference_mode()
def test_rocm_mxfp8_linear_matches_dequant_reference(backend, name, n, k, num_tokens):
    """Output is finite and matches an exact MXFP8 GEMM of the same inputs.

    The reference quantizes the activation with the same quantizer and then
    contracts in FP32, so the tolerance covers only kernel/accumulation error,
    not the MXFP8 quantization error both sides share.
    """
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )

    kernel_cls = _kernel_cls(backend, n, k)
    torch.manual_seed(num_tokens)
    device = "cuda"
    layer = _make_layer(n, k, device)
    kernel = kernel_cls(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)

    x = torch.randn(num_tokens, k, device=device, dtype=torch.bfloat16) * 0.5
    out = kernel.apply_weights(layer, x)

    assert out.shape == (num_tokens, n)
    assert torch.isfinite(out).all(), f"{name}: non-finite output"

    x_q, x_scale = mxfp8_e4m3_quantize(x)
    expected = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale).float().T
    )
    rel = (out.float() - expected).norm() / expected.norm()
    assert rel < 5e-3, f"{name}: relative error {rel:.4f}"


@pytest.mark.usefixtures("aiter_enabled")
@pytest.mark.parametrize("n,k", [(1056, 4128), (64, 256)])
@pytest.mark.parametrize("num_tokens", [1, 8192, 8193])
@torch.inference_mode()
def test_aiter_mxfp8_linear_forced_untuned_shape(monkeypatch, n, k, num_tokens):
    """A forced untuned (N, K) matches the reference on AITER's default tile,
    either side of its M <= 8192 bucket."""
    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8 import aiter
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterTritonMxfp8LinearKernel,
    )

    if not is_aiter_found_and_supported():
        pytest.skip("AITER is not available")
    assert not rocm_aiter_ops.is_triton_gemm_afp8wfp8_tuned(n, k)
    monkeypatch.setattr(aiter, "_aiter_backend_forced", lambda: True)
    config = Mxfp8LinearLayerConfig(weight_shape=(n, k))
    assert AiterTritonMxfp8LinearKernel.can_implement(config) == (True, None)

    torch.manual_seed(num_tokens)
    layer = _make_layer(n, k, "cuda")
    kernel = AiterTritonMxfp8LinearKernel(config)
    kernel.process_weights_after_loading(layer)
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16) * 0.5
    out = kernel.apply_weights(layer, x)

    x_q, x_scale = mxfp8_e4m3_quantize(x)
    expected = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale).float().T
    )
    assert torch.isfinite(out).all()
    assert _rel_err(out, expected) < 5e-3


@torch.inference_mode()
def test_rocm_mxfp8_linear_handles_extreme_magnitudes():
    """Rows that are all-zero or near the E4M3 range must not produce NaNs.

    A degenerate block makes the dynamic activation quantizer pick an extreme
    E8M0 scale; a zero row makes it pick the tiny-clamped one. Both feed
    `tl.dot_scaled` directly.
    """
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    torch.manual_seed(0)
    device = "cuda"
    n, k = 5120, 2048  # wo_b at TP=4
    layer = _make_layer(n, k, device)
    kernel = RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)

    x = torch.randn(8, k, device=device, dtype=torch.bfloat16)
    x[0] = 0.0
    x[1] = 1e-30
    x[2] = 400.0
    x[3, ::2] = 0.0

    out = kernel.apply_weights(layer, x)
    assert torch.isfinite(out).all()
    assert (out[0] == 0).all(), "an all-zero activation row must give a zero row"


# (name, N, K) of the DeepSeek-V4.1-Flash MXFP8 linears at TP=2 and TP=4. The
# checkpoint stores their scales in 32x32 blocks; shared_down at TP=4 has
# K % 128 != 0, which only the block-scaled GEMM runs natively.
V41_BLOCK32_SHAPES = [
    ("fused_wqa_wkv", 1280 + 512, 5120),
    ("wq_b_tp2", 64 * 512 // 2, 1280),
    ("indexer_wq_b", 32 * 128, 1280),
    ("wo_b_tp2", 5120, 8192 // 2),
    ("shared_gate_up_tp2", 2 * 2304 // 2, 5120),
    ("shared_down_tp2", 5120, 2304 // 2),
    ("shared_down_tp4", 5120, 2304 // 4),
]


def _make_block32_layer(n: int, k: int, device: str) -> torch.nn.Module:
    """An MXFP8 layer with 32x32 block scales, expanded per row as loaded."""
    blocks = (torch.randn(n, k, device=device) * 0.05).view(n // 32, 32, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=torch.finfo(torch.float32).tiny)
    bits = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    weight = (blocks * torch.exp2(127.0 - bits)[:, None, :, None]).view(n, k)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        weight.to(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        bits.to(torch.uint8).repeat_interleave(32, dim=0), requires_grad=False
    )
    return layer


@pytest.mark.parametrize("name,n,k", V41_BLOCK32_SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 33, 192, 1024])
@torch.inference_mode()
def test_rocm_mxfp8_linear_block32_matches_dequant_reference(name, n, k, num_tokens):
    """32x32 block scales stay compact and the block-scaled GEMM is exact.

    The token counts cover the packed, tiled and split-K configurations.
    """
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    torch.manual_seed(num_tokens)
    device = "cuda"
    layer = _make_block32_layer(n, k, device)
    row_scale = layer.weight_scale.data.clone()
    kernel = RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.shape == (n // 32, k // 32)

    x = torch.randn(num_tokens, k, device=device, dtype=torch.bfloat16) * 0.5
    out = kernel.apply_weights(layer, x)

    x_q, x_scale = mxfp8_e4m3_quantize(x)
    expected = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(layer.weight, row_scale).float().T
    )
    assert out.shape == (num_tokens, n)
    rel = (out.float() - expected).norm() / expected.norm()
    assert rel < 5e-3, f"{name}: relative error {rel:.4f}"


@torch.inference_mode()
def test_rocm_mxfp8_linear_keeps_per_row_scales():
    """Scales that differ within a 32-row block are not compacted."""
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    n, k = 64, 256
    layer = _make_block32_layer(n, k, "cuda")
    layer.weight_scale.data[1, 0] += 1
    kernel = RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    assert layer.weight_scale.shape == (n, k // 32)


def _split_k_case(packed: bool):
    """A 3-way in-launch split-K on shared_down TP4, with K and M tails."""
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_block32_gemm as g

    n, k, m = 5120, 576, 19
    layer = _make_block32_layer(n, k, "cuda")
    x_q, x_scale = mxfp8_e4m3_quantize(
        torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    )
    expected = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale).float().T
    )
    if packed:
        cfg = g._packed(16, 32, 128, 1, 2, 2, 16, 0, 3)
    else:
        cfg = g._tiled(32, 64, 128, 1, True, 4, 2, 16, 0, 3)
    args = (x_q, x_scale, layer.weight, layer.weight_scale.data[::32].contiguous())
    return g, cfg, args, expected


def _rel_err(out: torch.Tensor, expected: torch.Tensor) -> float:
    return ((out.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("packed", [True, False])
@torch.inference_mode()
def test_rocm_mxfp8_block32_split_k_in_launch(packed):
    """Splits summed by the tile's last program are exact and repeatable."""
    torch.manual_seed(0)
    g, cfg, args, expected = _split_k_case(packed)
    out = torch.empty_like(expected, dtype=torch.bfloat16)
    g._launch(*args, out, cfg)
    assert _rel_err(out, expected) < 5e-3
    first = out.clone()
    for _ in range(20):
        g._launch(*args, out, cfg)
        assert torch.equal(out, first)


@pytest.mark.parametrize("packed", [True, False])
@torch.inference_mode()
def test_rocm_mxfp8_block32_split_k_first_use_in_capture(packed):
    """A stream whose first split-K launch is being captured has no counters
    yet; it must fall back to an unfused split instead of failing."""
    torch.manual_seed(0)
    g, cfg, args, expected = _split_k_case(packed)
    out = torch.zeros_like(expected, dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        g._launch(*args, out, cfg)
    graph.replay()
    torch.accelerator.synchronize()
    assert _rel_err(out, expected) < 5e-3


FUSED_QUANT_SHAPES = [(6144, 1024), (6144, 768), (6144, 384), (8192, 512), (4096, 640)]
FUSED_QUANT_TOKENS = [1, 2, 3, 5, 8, 16]
FUSED_QUANT_CASES = [
    (n, k, m) for n, k in FUSED_QUANT_SHAPES for m in FUSED_QUANT_TOKENS
] + [(6144, 2048, m) for m in (1, 2, 3, 4)]


def _spy_launch(monkeypatch) -> list[bool]:
    """Record, per `_launch`, whether the activation quant ran in-kernel."""
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    fused: list[bool] = []
    real_launch = rocm_native._launch

    def spy(x, x_scale, *args, **kwargs):
        fused.append(x_scale is None)
        return real_launch(x, x_scale, *args, **kwargs)

    monkeypatch.setattr(rocm_native, "_launch", spy)
    return fused


def _mxfp8_weight(n: int, k: int):
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    return _mxfp8_e4m3_quantize_torch(weight)


@pytest.mark.parametrize("n,k,num_tokens", FUSED_QUANT_CASES, ids=lambda v: str(v))
@torch.inference_mode()
def test_rocm_mxfp8_fused_act_quant_bitwise_eq_unfused(monkeypatch, n, k, num_tokens):
    """Small-M bf16 GEMMs quantize the activation in-kernel, bit-exact with
    the unfused path: `mxfp8_e4m3_quantize` and the `_select_cfg` tile."""
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    torch.manual_seed(num_tokens)
    w, w_scale = _mxfp8_weight(n, k)
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
    x[0, :32] = 0.0  # an all-zero block clamps its scale byte to 0
    if num_tokens > 1:
        x[1] *= 3e6  # output beyond the fp16 range, which bf16 must keep

    assert rocm_native._select_fused_quant_cfg(num_tokens, n, k) is not None
    x_q, x_scale = mxfp8_e4m3_quantize(x)
    expected = torch.empty((num_tokens, n), dtype=torch.bfloat16, device="cuda")
    rocm_native._launch(
        x_q, x_scale, w, w_scale, expected, *rocm_native._select_cfg(num_tokens, n, k)
    )

    fused = _spy_launch(monkeypatch)
    out = rocm_native._mxfp8_dot_scaled_linear(x, w, w_scale)
    assert fused == [True]
    assert torch.isfinite(out).all()
    assert torch.equal(out, expected), (
        f"max abs diff {(out.float() - expected.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("num_rows", [1, 64, 65])
@torch.inference_mode()
def test_rocm_mxfp8_quantizer_matches_torch_on_degenerate_blocks(num_rows):
    """The fused ROCm quantizer must agree with the torch one, zeros included.

    An all-zero 32-element block clamps the E8M0 scale to 0, i.e. 2**-127 --
    subnormal in fp32 and flushed to zero on CDNA. Dividing by it turned the
    block into 0/0 == NaN, which then poisoned every output column of the GEMM
    that consumed it.
    """
    torch.manual_seed(num_rows)
    device = "cuda"
    x = torch.randn(num_rows, 128, device=device, dtype=torch.bfloat16)
    x[0] = 0.0  # all-zero row: every block clamps to scale byte 0
    x[-1, :32] = 0.0  # single zero block in an otherwise normal row
    x[-1, 32:64] = 1e-38  # denormal-ish block

    q_triton, s_triton = _mxfp8_e4m3_quantize_triton(x)
    q_torch, s_torch = _mxfp8_e4m3_quantize_torch(x)

    assert not torch.isnan(q_triton.float()).any()
    torch.testing.assert_close(s_triton, s_torch, rtol=0, atol=0)
    torch.testing.assert_close(
        q_triton.view(torch.uint8), q_torch.view(torch.uint8), rtol=0, atol=0
    )


# --- tiny-M fused quant+GEMM (rocm_mxfp8_block32_gemm_quant) -----------------
#
# Serving block32 linears at TP=4 that hit the fused path at decode,
# covering the K-structure variety: the multi-band K=5120 shape with the
# in-launch split-K tier (shared_gate_up), a second K=5120 tier, the
# masked-K-tail K=1280 (EVEN_K=False), a small-K tile, and a draft-model
# shape absent from the tuned table (_default_config tile).
FUSED_QUANT_SERVING_SHAPES = [
    ("shared_gate_up_tp4", 1152, 5120),
    ("fused_wqa_wkv", 1792, 5120),
    ("wq_b_tp4", 8192, 1280),
    ("shared_down_tp4", 5120, 576),
    ("default_config", 1024, 2048),
]

# Decode single, the DSpark k=5 hot M, and the M <= 8 tier bound.
FUSED_QUANT_MS = [1, 5, 8]


def _make_block32_weight(n: int, k: int, device: str, seed: int = 0):
    """e4m3 weight [n, k] with compact [n//32, k//32] E8M0 block scales."""
    torch.manual_seed(seed)
    blocks = (torch.randn(n, k, device=device) * 0.05).view(n // 32, 32, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=torch.finfo(torch.float32).tiny)
    bits = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    weight = (blocks * torch.exp2(127.0 - bits)[:, None, :, None]).view(n, k)
    return (
        weight.to(torch.float8_e4m3fn).contiguous(),
        bits.to(torch.uint8).contiguous(),
    )


def _stock(x, weight, weight_scale, out_dtype=torch.bfloat16):
    """The pre-fusion two-launch path, verbatim."""
    x_q, x_scale = mxfp8_e4m3_quantize(x)
    return rocm_mxfp8_block32_gemm(x_q, x_scale, weight, weight_scale, out_dtype)


def _fused_quant_hit(m, n, k) -> bool:
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_block32_gemm as g

    return (m, n, k) in g._FUSED_QUANT_HIT_SHAPES


@pytest.mark.parametrize("name,n,k", FUSED_QUANT_SERVING_SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("m", FUSED_QUANT_MS)
@torch.inference_mode()
def test_rocm_mxfp8_fused_quant_bit_exact_serving_shapes(name, n, k, m):
    """The fused output equals the stock two-launch path byte-for-byte at the
    serving shapes, and a high-precision QDQ fp32 reference within tolerance.

    The reference quantizes the activation with the same quantizer and then
    dequantizes both operands and contracts in fp32, so it is independent of
    the block32 GEMM kernel under test.
    """
    torch.manual_seed(m)
    weight, weight_scale = _make_block32_weight(n, k, "cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5

    expected = _stock(x, weight, weight_scale)
    out = rocm_mxfp8_block32_gemm_quant(x, weight, weight_scale, torch.bfloat16)
    out2 = rocm_mxfp8_block32_gemm_quant(x, weight, weight_scale, torch.bfloat16)

    assert _fused_quant_hit(m, n, k), f"{name}: fused fastpath did not engage at M={m}"
    assert torch.equal(out, expected), f"{name}: fused output differs from stock"
    assert torch.equal(out, out2), f"{name}: fused output not deterministic"

    x_q, x_scale = mxfp8_e4m3_quantize(x)
    row_scale = weight_scale.repeat_interleave(32, dim=0)
    reference = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(weight, row_scale).float().T
    )
    rel = (out.float() - reference).norm() / reference.norm()
    assert rel < 5e-3, f"{name}: fused output vs QDQ reference, rel err {rel:.4f}"


@torch.inference_mode()
def test_rocm_mxfp8_fused_quant_bit_exact_degenerate_blocks():
    """All-zero / denormal / huge / negative blocks quantize identically.

    An all-zero 32-block clamps the E8M0 scale to byte 0 (2**-127,
    subnormal in fp32): the reciprocal-form rescale must keep it NaN-free,
    exactly as the separate quantizer does.
    """
    n, k, m = 512, 1024, 6
    weight, weight_scale = _make_block32_weight(n, k, "cuda", seed=7)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    x[0] = 0.0  # all-zero row
    x[1, :32] = 0.0  # single zero block
    x[1, 32:64] = 1e-38  # denormal block
    x[2] = 3.0e30  # huge: scale byte clamps at 254
    x[3] = -x[3]  # negative mirror
    x[4, ::32] = 0.0  # zero at every block start

    expected = _stock(x, weight, weight_scale)
    out = rocm_mxfp8_block32_gemm_quant(x, weight, weight_scale, torch.bfloat16)
    assert _fused_quant_hit(m, n, k)
    assert torch.isfinite(out.float()).all(), "non-finite fused output"
    assert torch.equal(out, expected), "degenerate blocks differ from stock"


@torch.inference_mode()
def test_rocm_mxfp8_fused_quant_fallbacks_match_stock():
    """Ineligible inputs take the internal stock path, bit-identical."""
    n, k = 1024, 512
    weight, weight_scale = _make_block32_weight(n, k, "cuda", seed=11)

    # Non-contiguous bf16 x (stride-2 view).
    base = torch.randn(6, 2 * k, device="cuda", dtype=torch.bfloat16) * 0.5
    x_nc = base[:, ::2]
    assert not x_nc.is_contiguous()
    out = rocm_mxfp8_block32_gemm_quant(x_nc, weight, weight_scale, torch.bfloat16)
    assert not _fused_quant_hit(6, n, k), (
        "non-contiguous x must not take the fused path"
    )
    assert torch.equal(out, _stock(x_nc.contiguous(), weight, weight_scale))

    # fp32 x falls back (quantizer loads any float dtype, fused does not).
    x_f32 = torch.randn(6, k, device="cuda", dtype=torch.float32) * 0.5
    out = rocm_mxfp8_block32_gemm_quant(x_f32, weight, weight_scale, torch.float32)
    assert not _fused_quant_hit(6, n, k), "fp32 x must not take the fused path"
    assert torch.equal(out, _stock(x_f32, weight, weight_scale, torch.float32))

    # M > 8 (prefill-class) falls back.
    x_big = torch.randn(16, k, device="cuda", dtype=torch.bfloat16) * 0.5
    out = rocm_mxfp8_block32_gemm_quant(x_big, weight, weight_scale, torch.bfloat16)
    assert not _fused_quant_hit(16, n, k), "M=16 must not take the fused path"
    assert torch.equal(out, _stock(x_big, weight, weight_scale))

    # M = 0 returns an empty output.
    x0 = torch.randn(0, k, device="cuda", dtype=torch.bfloat16)
    out = rocm_mxfp8_block32_gemm_quant(x0, weight, weight_scale, torch.bfloat16)
    assert out.shape == (0, n)


@torch.inference_mode()
def test_rocm_mxfp8_fused_quant_per_row_scale_unaffected():
    """Regression guard: the per-row-scale branch of
    RocDotScaledMxfp8LinearKernel.apply_weights (weight_scale [N, K//32],
    NOT compacted to block32) must keep working when the block32 branch
    dispatches to the fused op. The numerics of this branch are owned by
    test_rocm_mxfp8_linear_matches_dequant_reference above; this test pins
    the dispatch interaction only.
    """
    n, k, m = 1152, 5120, 7
    torch.manual_seed(23)
    weight_bf16 = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    weight, weight_scale = _mxfp8_e4m3_quantize_torch(weight_bf16)
    assert weight_scale.shape == (n, k // 32), "expected per-row scales"

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    kernel = RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    # Non-uniform per-row scales are not compacted to [N//32, K//32].
    assert layer.weight_scale.shape[0] == n

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    out = kernel.apply_weights(layer, x)
    assert out.shape == (m, n)
    assert torch.isfinite(out.float()).all()
    # This branch never reaches the fused op.
    assert not _fused_quant_hit(m, n, k), (
        "per-row-scale layer must not hit the fused path"
    )


@pytest.mark.parametrize("warm_counters", [True, False])
@torch.inference_mode()
def test_rocm_mxfp8_fused_quant_cuda_graph_capture(warm_counters):
    """Capture+replay is bit-exact with and without warm split-K counters.

    shared_gate_up TP4 at M=6 uses the in-launch split-K config
    (fused_splits=3): with warmup the counters exist and the splits meet in
    one launch; captured first-use on a fresh stream has no counters and
    must fall back to the two-launch split-K (partials + reduce).
    """
    n, k, m = 1152, 5120, 6
    weight, weight_scale = _make_block32_weight(n, k, "cuda", seed=17)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    expected = _stock(x, weight, weight_scale)

    stream = torch.cuda.Stream()
    if warm_counters:
        with torch.cuda.stream(stream):
            warm = rocm_mxfp8_block32_gemm_quant(
                x, weight, weight_scale, torch.bfloat16
            )
        stream.synchronize()
        assert torch.equal(warm, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = rocm_mxfp8_block32_gemm_quant(x, weight, weight_scale, torch.bfloat16)
    for _ in range(3):
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out, expected), "replay differs from stock"


@pytest.fixture
def aiter_flydsl_mxfp8_kernel(monkeypatch):
    """`AiterFlyDSLMxfp8LinearKernel` with AITER linear on and every shape treated
    as tuned (an untuned one runs AITER's heuristic kernel)."""
    pytest.importorskip("aiter.ops.flydsl.batched_gemm_a8w8")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    monkeypatch.setattr(
        rocm_aiter_ops, "is_mxfp8_bpreshuffle_gemm_tuned", lambda n, k: True
    )
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield AiterFlyDSLMxfp8LinearKernel
    torch.set_default_dtype(prev_dtype)
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("name,n,k", M31_TP4_SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 128, 1024])
@torch.inference_mode()
def test_aiter_flydsl_mxfp8_linear_matches_dequant_reference(
    aiter_flydsl_mxfp8_kernel, name, n, k, num_tokens
):
    """Output matches an exact MXFP8 GEMM of the same inputs, and a
    pre-quantized activation gives the same bits as quantizing in the kernel."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    torch.manual_seed(num_tokens)
    layer = _make_layer(n, k, "cuda")
    w_q, w_scale = layer.weight.data.clone(), layer.weight_scale.data.clone()
    kernel = aiter_flydsl_mxfp8_kernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)

    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16) * 0.5
    out = kernel.apply_weights(layer, x)
    assert out.shape == (num_tokens, n) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all(), f"{name}: non-finite output"

    x_q, x_scale = mxfp8_e4m3_quantize(x)
    expected = (
        dequant_mxfp8_to_bf16(x_q, x_scale).float()
        @ dequant_mxfp8_to_bf16(w_q, w_scale).float().T
    )
    rel = (out.float() - expected).norm() / expected.norm()
    assert rel < 5e-3, f"{name}: relative error {rel:.4f}"

    qa = QuantizedActivation(x_q, x_scale, x.dtype, x.shape, kMxfp8Dynamic)
    assert torch.equal(kernel.apply_weights(layer, qa), out)


@torch.inference_mode()
def test_aiter_flydsl_mxfp8_linear_cuda_graph_replay(aiter_flydsl_mxfp8_kernel):
    n, k, m = 2560, 6144, 16
    layer = _make_layer(n, k, "cuda")
    kernel = aiter_flydsl_mxfp8_kernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    eager = kernel.apply_weights(layer, x)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x)
    x.copy_(torch.randn_like(x))
    graph.replay()
    assert torch.equal(captured, kernel.apply_weights(layer, x))
    assert not torch.equal(captured, eager)


@torch.inference_mode()
def test_aiter_flydsl_mxfp8_row_major_weight(aiter_flydsl_mxfp8_kernel):
    """`row_major_weight` undoes the kernel's (16, 16) preshuffle, and returns
    the weight as is for a layer the Triton kernel runs."""
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        row_major_weight,
    )

    n, k = 2560, 6144
    layer = _make_layer(n, k, "cuda")
    w = layer.weight.data.clone()
    kernel = aiter_flydsl_mxfp8_kernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    layer.quant_method = SimpleNamespace(kernel=kernel)
    kernel.process_weights_after_loading(layer)
    assert not torch.equal(layer.weight.view(torch.uint8), w.view(torch.uint8))
    assert torch.equal(row_major_weight(layer).view(torch.uint8), w.view(torch.uint8))

    triton_layer = _make_layer(n, k, "cuda")
    triton = RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    triton_layer.quant_method = SimpleNamespace(kernel=triton)
    triton.process_weights_after_loading(triton_layer)
    assert row_major_weight(triton_layer).data_ptr() == triton_layer.weight.data_ptr()


@pytest.fixture
def flydsl(monkeypatch: pytest.MonkeyPatch):
    """AITER linear on in a bf16 model; skips unless AITER's FlyDSL GEMMs run."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    config = Mxfp8LinearLayerConfig(weight_shape=(32, 64))
    try:
        if not RocmDotScaledMxfp8LinearKernel(config).flydsl_enabled:
            pytest.skip("requires AITER on gfx950")
        yield
    finally:
        torch.set_default_dtype(prev_dtype)
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def _require_tuned(n: int, k: int, batch: int | None = None) -> None:
    """Skips unless AITER has tuned 32x32 rows here (they are keyed by CU count,
    so e.g. a partitioned MI355X has none and its layers keep Triton)."""
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_mxfp8_block32_bpreshuffle_gemm_tuned(n, k, batch):
        pytest.skip(f"AITER has no tuned 32x32 rows for N={n}, K={k} on this GPU")


def _load(layer: torch.nn.Module, flydsl: bool) -> RocmDotScaledMxfp8LinearKernel:
    kernel = RocmDotScaledMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=tuple(layer.weight.shape))
    )
    kernel.flydsl_enabled &= flydsl
    kernel.process_weights_after_loading(layer)
    return kernel


@pytest.mark.parametrize(
    "n,k", [(32768, 1280), (5120, 8192), (1792, 5120)], ids=["wq_b", "wo_b", "wqa"]
)
@pytest.mark.parametrize("m", [1, 48, 704, 4096])
@torch.inference_mode()
def test_rocm_mxfp8_linear_flydsl_matches_triton(flydsl, n, k, m):
    """DeepSeek V4.1 linears AITER has tuned rows for are preshuffled in place
    and run its FlyDSL GEMMs, which agree with the Triton GEMM."""
    _require_tuned(n, k)
    torch.manual_seed(m)
    layer = _make_block32_layer(n, k, "cuda")
    ref_layer = copy.deepcopy(layer)
    kernel, ref = _load(layer, True), _load(ref_layer, False)
    assert layer.weight_preshuffled.data_ptr() == layer.weight.data_ptr()
    assert ref_layer.weight_preshuffled is None

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    expected = ref.apply_weights(ref_layer, x).float()
    assert _rel_err(kernel.apply_weights(layer, x), expected) < 1e-3


@pytest.mark.parametrize("m", [1, 72, 4096])
@torch.inference_mode()
def test_rocm_mxfp8_wo_a_flydsl_matches_triton(flydsl, m):
    """wo_a (G=8) on AITER's batched GEMMs agrees with the Triton BMM."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    n_groups, rank, group_dim = 8, 1024, 4096
    _require_tuned(rank, group_dim, n_groups)
    torch.manual_seed(m)
    wo_a = _make_block32_layer(n_groups * rank, group_dim, "cuda")
    wo_a.bmm_batch_size = n_groups
    ref_wo_a = copy.deepcopy(wo_a)
    _load(wo_a, True), _load(ref_wo_a, False)
    assert wo_a.weight_preshuffled is not None
    a, a_scale = mxfp8_e4m3_quantize(
        torch.randn(m, n_groups * group_dim, device="cuda", dtype=torch.bfloat16)
    )
    out = rocm_mxfp8_wo_a_bmm(a, a_scale, wo_a, n_groups, rank)
    expected = rocm_mxfp8_wo_a_bmm(a, a_scale, ref_wo_a, n_groups, rank).float()
    assert _rel_err(out, expected) < 1e-3


@pytest.mark.parametrize(
    "num_tokens,n,k,expected",
    [
        # Short-K large prefill takes the 128x128x128 two-stage tile.
        (2048, 6144, 768, (128, 128, 128, 8, 2)),
        (16384, 7168, 512, (128, 128, 128, 8, 2)),
        (1025, 1153, 896, (128, 128, 128, 8, 2)),
        # Boundaries keep the existing rules.
        (1024, 6144, 768, None),
        (2048, 1024, 768, None),
        (2048, 6144, 1152, None),
        (2048, 6144, 2048, None),
    ],
)
def test_rocm_mxfp8_linear_short_k_prefill_tile(
    monkeypatch, num_tokens, n, k, expected
):
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native

    short_k_tile = (128, 128, 128, 8, 2)
    monkeypatch.setattr(rocm_native, "_ON_GFX950", True)
    monkeypatch.setattr(rocm_native, "_ON_CDNA4", False)
    monkeypatch.setattr(rocm_native, "num_compute_units", lambda: 256)
    cfg = rocm_native._select_cfg(num_tokens, n, k)
    if expected is None:
        assert cfg != short_k_tile, cfg
    else:
        assert cfg == expected
    monkeypatch.setattr(rocm_native, "_ON_GFX950", False)
    assert rocm_native._select_cfg(num_tokens, n, k) != short_k_tile or expected is None
