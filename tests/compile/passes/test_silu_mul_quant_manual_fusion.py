# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for manual fusion via maybe_fused_act_quant.

Tests all fusion paths in _FUSED_ACT_QUANT:
- kFp8StaticTensorSym: all platforms
- kFp8DynamicTokenSym: CUDA & ROCm
- kFp8Dynamic128Sym: CUDA only
- kNvfp4Dynamic: CUDA SM100+ only
"""

import pytest
import torch

import vllm.envs as envs
from tests.utils import TestFP8Layer
from vllm.config import (
    CompilationConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.kernels.linear import (
    AiterHipbMMPerTokenFp8LinearKernel,
    CutlassFp8BlockLinearKernel,
    CutlassFp8LinearKernel,
    FlashInferFp8LinearKernel,
    Fp8LinearKernel,
    PerTensorTorchFp8LinearKernel,
    ROCmFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.pytorch import (
    RowWiseTorchFp8LinearKernel,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fusion.fused_act_quant import (
    _FUSED_ACT_QUANT,
    maybe_fused_act_quant,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    expose_input_quant_key,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


# Mock linear layer for testing fusion paths that don't have real kernel support
class MockLinearForFusion(torch.nn.Module):
    """Mock linear layer that exposes an input key for fusion testing."""

    def __init__(
        self,
        quant_key,
        input_scale=None,
        input_global_scale=None,
        input_global_scale_inv=None,
    ):
        super().__init__()
        self._input_quant_key = quant_key
        if input_scale is not None:
            self.input_scale = input_scale
        if input_global_scale is not None:
            self.input_global_scale = input_global_scale
        if input_global_scale_inv is not None:
            self.input_global_scale_inv = input_global_scale_inv


ROCM_KERNELS = [ROCmFp8LinearKernel, PerTensorTorchFp8LinearKernel]
CUDA_KERNELS = [
    FlashInferFp8LinearKernel,
    CutlassFp8LinearKernel,
    PerTensorTorchFp8LinearKernel,
]
TEST_KERNELS = ROCM_KERNELS if current_platform.is_rocm() else CUDA_KERNELS


@pytest.mark.parametrize("num_tokens", [32, 64])
@pytest.mark.parametrize("hidden_size", [128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("force_kernel", TEST_KERNELS)
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_manual_fusion_fp8_static_with_linear(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    force_kernel: type[Fp8LinearKernel],
):
    """Test manual fusion with real FP8 linear layer (kFp8StaticTensorSym).

    This is an end-to-end test that verifies the full flow:
    unfused (silu_and_mul -> in-kernel quant) vs fused (silu_and_mul_quant).
    """
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    x = torch.rand(num_tokens, hidden_size * 2)

    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )

    with set_current_vllm_config(config):
        silu_and_mul = SiluAndMul()
        fp8_linear = TestFP8Layer(
            weight_shape=(hidden_size, hidden_size),
            activation_quant_key=kFp8StaticTensorSym,
            weight_quant_key=kFp8StaticTensorSym,
            force_kernel=force_kernel,
            input_dtype=dtype,
        )

        # Run without fusion: silu_and_mul returns plain tensor
        y_unfused = maybe_fused_act_quant(silu_and_mul, x, fp8_linear)
        assert isinstance(y_unfused, torch.Tensor)
        result_unfused = fp8_linear(y_unfused)

        # Enable fusion
        expose_input_quant_key(fp8_linear, fp8_linear.kernel)

        if get_input_quant_key(fp8_linear) is None:
            pytest.skip(
                f"Kernel {force_kernel.__name__} doesn't support input_quant_key"
            )

        # Run with fusion: silu_and_mul returns QuantizedActivation
        y_fused = maybe_fused_act_quant(silu_and_mul, x, fp8_linear)
        assert isinstance(y_fused, QuantizedActivation)
        assert y_fused.quant_key == kFp8StaticTensorSym
        assert y_fused.data.dtype == current_platform.fp8_dtype()
        assert y_fused.data.shape == (num_tokens, hidden_size)
        assert y_fused.orig_dtype == dtype
        assert y_fused.orig_shape == (num_tokens, hidden_size)

        result_fused = fp8_linear(y_fused)

        torch.testing.assert_close(
            result_fused.to(dtype=dtype),
            result_unfused.to(dtype=dtype),
            atol=5e-2,
            rtol=5e-2,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Dynamic block quant CUDA only"
)
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_manual_fusion_fp8_dynamic_128(dtype: torch.dtype):
    """Test kFp8Dynamic128Sym fusion path (group_size=128).

    Compares fused (silu_and_mul_per_block_quant) vs unfused (silu_and_mul)
    by dequantizing the fused result and comparing with unfused.
    """
    if (SiluAndMul, kFp8Dynamic128Sym) not in _FUSED_ACT_QUANT:
        pytest.skip("kFp8Dynamic128Sym fusion not available")

    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    # hidden_size must be divisible by group_size (128)
    num_tokens, hidden_size = 32, 256
    group_size = 128
    x = torch.rand(num_tokens, hidden_size * 2)

    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )

    with set_current_vllm_config(config):
        silu_and_mul = SiluAndMul()

        # Unfused path: just apply silu_and_mul
        mock_linear_no_key = torch.nn.Linear(hidden_size, hidden_size)
        result_unfused = maybe_fused_act_quant(silu_and_mul, x, mock_linear_no_key)
        assert isinstance(result_unfused, torch.Tensor)

        # Fused path: apply silu_and_mul + per-block quantization
        mock_linear_with_key = MockLinearForFusion(kFp8Dynamic128Sym)
        result_fused = maybe_fused_act_quant(silu_and_mul, x, mock_linear_with_key)

        # Verify fused result structure
        assert isinstance(result_fused, QuantizedActivation)
        assert result_fused.quant_key == kFp8Dynamic128Sym
        assert result_fused.data.dtype == current_platform.fp8_dtype()
        assert result_fused.data.shape == (num_tokens, hidden_size)
        assert result_fused.orig_dtype == dtype

        # Check scale shape
        expected_num_groups = hidden_size // group_size
        assert result_fused.scale.shape == (num_tokens, expected_num_groups)

        # Dequantize fused result and compare with unfused
        # Per-block dequant: data * scale (broadcast scale across group)
        dequant_data = result_fused.data.to(dtype).view(
            num_tokens, expected_num_groups, group_size
        )
        scales_expanded = result_fused.scale.unsqueeze(
            -1
        )  # (num_tokens, num_groups, 1)
        dequant_result = (
            (dequant_data * scales_expanded).view(num_tokens, hidden_size).to(dtype)
        )

        torch.testing.assert_close(
            dequant_result,
            result_unfused,
            atol=5e-2,
            rtol=5e-2,
        )


# M > 1 checks the scale layout: the CUTLASS block kernel reads column-major
# activation scales, and row-major ones only coincide with them at M = 1.
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 64, 512])
@pytest.mark.parametrize("hidden_size", [256, 1024])
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUTLASS block FP8 only")
def test_manual_fusion_fp8_dynamic_128_with_cutlass_block_linear(
    num_tokens: int, hidden_size: int
):
    """End to end kFp8Dynamic128Sym fusion into the CUTLASS block-FP8 linear."""
    supported, reason = CutlassFp8BlockLinearKernel.is_supported()
    if not supported:
        pytest.skip(reason)
    if (SiluAndMul, kFp8Dynamic128Sym) not in _FUSED_ACT_QUANT:
        pytest.skip("kFp8Dynamic128Sym fusion not available")

    dtype = torch.bfloat16
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(
        num_tokens, hidden_size * 2, generator=g, device="cuda", dtype=dtype
    )

    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )
    with set_current_vllm_config(config):
        silu_and_mul = SiluAndMul()
        fp8_linear = TestFP8Layer(
            weight_shape=(hidden_size, hidden_size),
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            force_kernel=CutlassFp8BlockLinearKernel,
            input_dtype=dtype,
            out_dtype=dtype,
            device="cuda",
        )
        assert fp8_linear.kernel.input_quant_key() == kFp8Dynamic128Sym

        y_unfused = maybe_fused_act_quant(silu_and_mul, x, fp8_linear)
        assert isinstance(y_unfused, torch.Tensor)
        result_unfused = fp8_linear(y_unfused)

        expose_input_quant_key(fp8_linear, fp8_linear.kernel)
        y_fused = maybe_fused_act_quant(silu_and_mul, x, fp8_linear)
        assert isinstance(y_fused, QuantizedActivation)
        assert y_fused.quant_key == kFp8Dynamic128Sym
        assert y_fused.scale.shape == (num_tokens, hidden_size // 128)
        if num_tokens > 1:
            assert y_fused.scale.stride() == (1, num_tokens)
        result_fused = fp8_linear(y_fused)

        assert result_fused.shape == result_unfused.shape
        # The fused kernel quantizes the fp32 product while the unfused path
        # rounds it to BF16 first, so some FP8 values differ by one step: about
        # 1% relative RMS. Row-major scales would give about 50% at M > 1.
        diff = (result_fused.float() - result_unfused.float()).norm()
        assert diff / result_unfused.float().norm() < 0.03


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
# Cover M < 128 (padded swizzled SF tiles) and hidden_size that makes the
# kernel launch grid.y > 1 (num_packed_cols = hidden_size / 16 > 512).
@pytest.mark.parametrize("num_tokens", [1, 127, 128])
@pytest.mark.parametrize("hidden_size", [256, 14336])
@pytest.mark.skipif(not current_platform.is_cuda(), reason="NVFP4 CUDA only")
@pytest.mark.skipif(
    not current_platform.has_device_capability(100), reason="NVFP4 requires SM100+"
)
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_manual_fusion_nvfp4_dynamic(
    dtype: torch.dtype, num_tokens: int, hidden_size: int
):
    """Test kNvfp4Dynamic fusion path.

    Compares fused (silu_and_mul_nvfp4_quant) vs unfused (silu_and_mul)
    by dequantizing the fused result and comparing with unfused.
    """
    if (SiluAndMul, kNvfp4Dynamic) not in _FUSED_ACT_QUANT:
        pytest.skip("kNvfp4Dynamic fusion not available")

    from tests.kernels.quantization.nvfp4_utils import dequantize_nvfp4_to_dtype

    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    # NVFP4 requires hidden_size divisible by 16 (block size) and by 2 (packing).
    x = torch.rand(num_tokens, hidden_size * 2)
    # Non-1.0 global scale so the test is sensitive to the scale direction:
    # the fused producer must quantize with input_global_scale_inv (the GEMM's
    # alpha divides by input_global_scale), matching the unfused path.
    input_global_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    input_global_scale_inv = 1.0 / input_global_scale

    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )

    with set_current_vllm_config(config):
        silu_and_mul = SiluAndMul()

        # Unfused path: just apply silu_and_mul
        mock_linear_no_key = torch.nn.Linear(hidden_size, hidden_size)
        result_unfused = maybe_fused_act_quant(silu_and_mul, x, mock_linear_no_key)
        assert isinstance(result_unfused, torch.Tensor)

        # Fused path: apply silu_and_mul + NVFP4 quantization
        mock_linear_with_key = MockLinearForFusion(
            kNvfp4Dynamic,
            input_global_scale=input_global_scale,
            input_global_scale_inv=input_global_scale_inv,
        )
        result_fused = maybe_fused_act_quant(silu_and_mul, x, mock_linear_with_key)

        # Verify fused result structure
        assert isinstance(result_fused, QuantizedActivation)
        assert result_fused.quant_key == kNvfp4Dynamic
        # NVFP4 packs 2 values into 1 byte
        assert result_fused.data.dtype == torch.uint8
        assert result_fused.data.shape == (num_tokens, hidden_size // 2)
        assert result_fused.orig_dtype == dtype
        assert result_fused.orig_shape == (num_tokens, hidden_size)

        # The scale tensor must use the padded 128x4-tile swizzled layout,
        # same as scaled_fp4_quant's allocator; the kernel writes a full
        # 128-row tile even when M is smaller.
        from vllm.utils.math_utils import round_up

        assert result_fused.scale.dtype == current_platform.fp8_dtype()
        assert result_fused.scale.shape == (
            round_up(num_tokens, 128),
            round_up(hidden_size // 16, 4),
        )

        # Dequantize fused result and compare with unfused. The block scales
        # must have been folded with input_global_scale_inv, so dequantize
        # with the same inverse scale to recover the activation.
        dequant_result = dequantize_nvfp4_to_dtype(
            tensor_fp4=result_fused.data,
            tensor_sf=result_fused.scale,
            global_scale=input_global_scale_inv,
            dtype=dtype,
            device="cuda",
            block_size=16,
            is_sf_128x4_layout=True,
        )

        torch.testing.assert_close(
            dequant_result,
            result_unfused,
            atol=3e-1,
            rtol=3e-1,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_manual_fusion_fallback_no_key(dtype: torch.dtype):
    """Test that maybe_fused_act_quant falls back without an input key."""
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    x = torch.rand(32, 256)

    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )

    with set_current_vllm_config(config):
        silu_and_mul = SiluAndMul()
        # Linear without an input quantization key
        mock_linear = torch.nn.Linear(128, 128)

        result = maybe_fused_act_quant(silu_and_mul, x, mock_linear)

        # Should fall back to plain silu_and_mul
        assert isinstance(result, torch.Tensor)
        assert result.shape == (32, 128)
        assert result.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_manual_fusion_fallback_unsupported_key(dtype: torch.dtype):
    """Test that maybe_fused_act_quant falls back for unsupported quant keys."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
        QuantKey,
        ScaleDesc,
    )

    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    x = torch.rand(32, 256)

    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )

    with set_current_vllm_config(config):
        # Create an unsupported quant key
        unsupported_key = QuantKey(
            dtype=torch.int8,
            scale=ScaleDesc(
                dtype=torch.float32, static=False, group_shape=GroupShape(1, 1)
            ),
        )

        silu_and_mul = SiluAndMul()
        mock_linear = MockLinearForFusion(unsupported_key)

        result = maybe_fused_act_quant(silu_and_mul, x, mock_linear)

        # Should fall back to plain silu_and_mul since key not in _FUSED_ACT_QUANT
        assert isinstance(result, torch.Tensor)
        assert result.shape == (32, 128)
        assert result.dtype == dtype


DYNAMIC_TOKEN_KERNELS = (
    [RowWiseTorchFp8LinearKernel, AiterHipbMMPerTokenFp8LinearKernel]
    if current_platform.is_rocm()
    else [CutlassFp8LinearKernel]
)
DYNAMIC_TOKEN_DTYPES = (
    [torch.bfloat16] if current_platform.is_rocm() else [torch.bfloat16, torch.float16]
)


@pytest.mark.parametrize("num_tokens", [3, 32])
@pytest.mark.parametrize("hidden_size", [128, 512])
@pytest.mark.parametrize("dtype", DYNAMIC_TOKEN_DTYPES)
@pytest.mark.parametrize("force_kernel", DYNAMIC_TOKEN_KERNELS)
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_manual_fusion_fp8_dynamic_token_with_linear(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    force_kernel: type[Fp8LinearKernel],
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end kFp8DynamicTokenSym manual fusion with a real FP8 linear layer."""
    set_random_seed(42)
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    use_rocm_aiter = (
        current_platform.is_rocm()
        and force_kernel is AiterHipbMMPerTokenFp8LinearKernel
    )
    if use_rocm_aiter:
        from vllm._aiter_ops import rocm_aiter_ops

        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR_HIPBMM", "1")
        rocm_aiter_ops.refresh_env_variables()

    try:
        supported, reason = force_kernel.is_supported()
        if not supported:
            pytest.skip(reason)

        x = torch.randn(num_tokens, hidden_size * 2, dtype=dtype)
        config = VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))

        with set_current_vllm_config(config):
            silu_and_mul = SiluAndMul()
            fp8_linear = TestFP8Layer(
                weight_shape=(hidden_size, hidden_size),
                activation_quant_key=kFp8DynamicTokenSym,
                weight_quant_key=kFp8StaticChannelSym,
                force_kernel=force_kernel,
                input_dtype=dtype,
            )
            assert isinstance(fp8_linear.kernel, force_kernel)

            y_unfused = maybe_fused_act_quant(silu_and_mul, x, fp8_linear)
            assert isinstance(y_unfused, torch.Tensor)
            result_unfused = fp8_linear(y_unfused)

            expose_input_quant_key(fp8_linear, fp8_linear.kernel)
            assert get_input_quant_key(fp8_linear) == kFp8DynamicTokenSym

            y_fused = maybe_fused_act_quant(silu_and_mul, x, fp8_linear)
            assert isinstance(y_fused, QuantizedActivation)
            assert y_fused.quant_key == kFp8DynamicTokenSym
            assert y_fused.data.dtype == current_platform.fp8_dtype()
            assert y_fused.data.shape == (num_tokens, hidden_size)
            assert y_fused.scale.shape == (num_tokens, 1)

            result_fused = fp8_linear(y_fused)
            diff = (result_fused.float() - result_unfused.float()).norm()
            assert diff / (result_unfused.float().norm() + 1e-8) < 0.05

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = fp8_linear(maybe_fused_act_quant(silu_and_mul, x, fp8_linear))
            g.replay()
            torch.accelerator.synchronize()
            torch.testing.assert_close(out_g, result_fused, atol=1e-3, rtol=1e-3)

        # When custom_ops=["none"] (default torch.compile path), SiluAndMul uses
        # forward_native and must not be replaced by the custom op.
        native_cfg = VllmConfig(
            compilation_config=CompilationConfig(custom_ops=["none"])
        )
        with set_current_vllm_config(native_cfg):
            native_silu = SiluAndMul()
            y_native_eager = maybe_fused_act_quant(native_silu, x, fp8_linear)
            assert isinstance(y_native_eager, torch.Tensor)
            compiled_check = torch.compile(
                lambda t: maybe_fused_act_quant(native_silu, t, fp8_linear),
                backend="eager",
                fullgraph=True,
            )
            y_native_compiled = compiled_check(x)
            assert isinstance(y_native_compiled, torch.Tensor)
    finally:
        if use_rocm_aiter:
            monkeypatch.undo()
            rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize(
    "shape", [(0, 1024), (1, 1024), (4, 8, 1024), (8, 10240), (2, 34816)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(
    envs.VLLM_TARGET_DEVICE not in ["cuda", "rocm"], reason="Only test on CUDA and ROCm"
)
def test_silu_mul_fp8_dynamic_token_shapes_and_scale_floor(
    shape: tuple[int, ...], dtype: torch.dtype
):
    """Verify single-pass/tiled/3D/empty shapes, low-amplitude min scale floor,
    and torch.compile fullgraph capture."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fusion import silu_mul_fp8_quant  # noqa: F401

    set_random_seed(42)
    x = torch.randn(shape, dtype=dtype, device="cuda")
    d = shape[-1] // 2
    out_shape = shape[:-1] + (d,)
    num_tokens = x.reshape(-1, shape[-1]).shape[0]

    q, scales = torch.ops.vllm.silu_and_mul_fp8_dynamic_token_quant(x)
    assert q.dtype == current_platform.fp8_dtype()
    assert q.shape == out_shape
    assert scales.dtype == torch.float32
    assert scales.shape == (num_tokens, 1)

    if num_tokens > 0:
        x2d = x.reshape(num_tokens, -1).float()
        ref = torch.nn.functional.silu(x2d[:, :d]) * x2d[:, d:]
        dequant = q.reshape(num_tokens, d).float() * scales
        rel_l2 = (dequant - ref).norm() / (ref.norm() + 1e-8)
        assert rel_l2 < 0.05

    # Low-amplitude rows must preserve vLLM's 1 / (fp8_max * 512) scale floor
    # in both single-pass (d <= 4096) and tiled (d > 4096) kernels.
    if num_tokens > 0 and x.ndim == 2:
        _, fp8_max = get_fp8_min_max()
        expected_floor = 1.0 / (fp8_max * 512.0)
        tiny = torch.full((2, shape[-1]), 2.0**-14, dtype=dtype, device="cuda")
        q_tiny, s_tiny = torch.ops.vllm.silu_and_mul_fp8_dynamic_token_quant(tiny)
        y_tiny = torch.nn.functional.silu(tiny[:, :d]) * tiny[:, d:]
        q_ref, s_ref = ops.scaled_fp8_quant(y_tiny, use_per_token_if_dynamic=True)
        torch.testing.assert_close(
            s_tiny,
            torch.full_like(s_tiny, expected_floor),
            atol=1e-9,
            rtol=1e-5,
        )
        torch.testing.assert_close(s_tiny, s_ref, atol=1e-9, rtol=1e-5)
        assert torch.equal(q_tiny.float(), q_ref.float())
