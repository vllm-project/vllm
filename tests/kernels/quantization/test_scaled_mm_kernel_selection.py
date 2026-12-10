# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FP8 and INT8 linear kernel selection logic (CPU-only).

Run `pytest tests/kernels/quantization/test_scaled_mm_kernel_selection.py`.
"""

import inspect
import sys
from abc import ABC
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm._custom_ops as ops
import vllm.envs as envs
from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_KERNELS,
    _POSSIBLE_NVFP4_KERNELS,
    AiterFp8BlockLinearKernel,
    AiterInt8LinearKernel,
    CPUInt8LinearKernel,
    Fp8BlockLinearKernel,
    Fp8LinearKernel,
    Fp8LinearLayerConfig,
    HummingFp8LinearKernel,
    Int8LinearKernel,
    Int8LinearLayerConfig,
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    TritonFp8BlockLinearKernel,
    TritonInt8LinearKernel,
    XPUFp8BlockLinearKernel,
    XPUFp8W8A16BlockLinearKernel,
    XPUW8A8Fp8LinearKernel,
    XPUW8A16Fp8LinearKernel,
    _get_linear_backend,
    _resolve_backend_kernels,
    init_fp8_linear_kernel,
    init_int8_linear_kernel,
    register_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8.block_base import (
    FP8BlockParams,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)
from vllm.model_executor.layers.quantization.utils.humming import prioritize_humming
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import PlatformEnum, current_platform
from vllm.utils.deep_gemm import is_deep_gemm_fp8_linear_requested

pytestmark = pytest.mark.cpu_test


def _make_cpu_block_layer(
    *, n: int, k: int, scale_dtype: torch.dtype
) -> torch.nn.Module:
    fp8 = torch.float8_e4m3fn
    weight_scale = torch.rand(n // 128, k // 128, dtype=torch.float32) * 0.05 + 0.01
    weight = torch.clamp(
        torch.randn(n, k, dtype=torch.float32)
        / weight_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1),
        -200.0,
        200.0,
    ).to(fp8)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(
        weight_scale.to(scale_dtype), requires_grad=False
    )
    layer.input_scale = None
    layer.input_scale_ub = None
    return layer


def _make_cpu_activation(m: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    fp8 = torch.float8_e4m3fn
    activation_scale = torch.rand(m, k // 128, dtype=torch.float32) * 0.05 + 0.01
    activation = torch.clamp(
        torch.randn(m, k, dtype=torch.float32)
        / activation_scale.repeat_interleave(128, dim=1),
        -200.0,
        200.0,
    ).to(fp8)
    return activation.contiguous(), activation_scale.contiguous()


def _blockscale_reference_cpu(
    a: torch.Tensor,
    w: torch.Tensor,
    a_scale: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    if w_scale.dtype == torch.float8_e8m0fnu:
        w_scale = _upcast_e8m0_to_fp32(w_scale)
    a_dequant = a.float() * a_scale.repeat_interleave(128, dim=1)
    w_dequant = w.float() * w_scale.repeat_interleave(128, dim=0).repeat_interleave(
        128, dim=1
    )
    return (a_dequant @ w_dequant.t()).to(torch.bfloat16)


def test_auto_linear_backend_is_unchanged_without_overrides():
    kernels: list[type] = [object]
    quantizations = (
        "fp8_block_w8a8",
        "fp8_w8a8",
        "int8_w8a8",
        "mixed_precision",
        "mxfp8",
        "mxfp4",
        "mxfp6",
        "w8a16_fp8",
        "nvfp4_w4a4",
        "nvfp4_w4a16",
    )
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))

    with set_current_vllm_config(config):
        for quantization in quantizations:
            assert _get_linear_backend(quantization=quantization) == "auto"
            assert (
                _resolve_backend_kernels(kernels, "test", quantization=quantization)
                is kernels
            )


def test_linear_backend_override_is_quantization_specific():
    config = VllmConfig(
        kernel_config=KernelConfig(
            linear_backend="cutlass",
            linear_backend_per_quant={"nvfp4_w4a16": "humming"},
        )
    )

    with set_current_vllm_config(config):
        assert _get_linear_backend(quantization="nvfp4_w4a16") == "humming"
        assert _get_linear_backend(quantization="nvfp4_w4a4") == "cutlass"
        assert _get_linear_backend(quantization="fp8_w8a8") == "cutlass"


@pytest.mark.parametrize("strict", [False, True])
@patch.object(HummingFp8LinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_fp8_linear_backend_override(platform_mock, _, monkeypatch, strict):
    """Humming FP8 linear is weight-only, so it runs W8A8 layers as W8A16
    unless VLLM_STRICT_QUANT_SCHEME forbids that."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    platform_mock._enum = PlatformEnum.CUDA
    config = VllmConfig(
        kernel_config=KernelConfig(
            linear_backend="cutlass",
            linear_backend_per_quant={"fp8_w8a8": "humming"},
        )
    )

    def init_kernel():
        return init_fp8_linear_kernel(
            activation_quant_key=kFp8StaticTensorSym,
            weight_quant_key=kFp8StaticTensorSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(128, 128),
        )

    with set_current_vllm_config(config):
        if strict:
            with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
                init_kernel()
        else:
            assert type(init_kernel()) is HummingFp8LinearKernel


@patch.object(
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    "is_supported",
    return_value=(True, None),
)
@patch.object(AiterFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch.object(TritonFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.current_platform")
@pytest.mark.parametrize(
    ("backend", "expected_kernel"),
    [
        ("auto", RocmGfx1151SkinnyFp8BlockScaledMMKernel),
        ("aiter", AiterFp8BlockLinearKernel),
        ("triton", TritonFp8BlockLinearKernel),
    ],
)
def test_fp8_block_linear_backend_override_controls_generic_selector(
    platform_mock,
    _triton_supported,
    _aiter_supported,
    _skinny_supported,
    backend,
    expected_kernel,
):
    platform_mock._enum = PlatformEnum.ROCM
    config = VllmConfig(kernel_config=KernelConfig(linear_backend=backend))

    with set_current_vllm_config(config):
        kernel = init_fp8_linear_kernel(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(1536, 4096),
        )

    assert type(kernel) is expected_kernel


@patch.object(
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    "is_supported",
    return_value=(True, None),
)
@patch.object(AiterFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch.object(TritonFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.current_platform")
@pytest.mark.parametrize(
    ("aiter_supported_shape", "expected_fallback"),
    [
        (True, AiterFp8BlockLinearKernel),
        (False, TritonFp8BlockLinearKernel),
    ],
)
def test_fp8_block_generic_skinny_resolves_original_upstream_fallback(
    platform_mock,
    _triton_supported,
    _aiter_supported,
    _skinny_supported,
    aiter_supported_shape,
    expected_fallback,
):
    platform_mock._enum = PlatformEnum.ROCM
    platform_mock.is_rocm.return_value = True
    platform_mock.is_fp8_fnuz.return_value = False
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))

    with (
        patch.object(
            RocmGfx1151SkinnyFp8BlockScaledMMKernel,
            "can_implement",
            return_value=(True, None),
        ),
        patch.object(
            AiterFp8BlockLinearKernel,
            "can_implement",
            return_value=(
                (True, None)
                if aiter_supported_shape
                else (False, "not in the aiter Triton blockscale tuned list")
            ),
        ),
        patch.object(
            TritonFp8BlockLinearKernel,
            "can_implement",
            return_value=(True, None),
        ),
        set_current_vllm_config(config),
    ):
        kernel = init_fp8_linear_kernel(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(1536, 4096),
        )

    assert type(kernel) is RocmGfx1151SkinnyFp8BlockScaledMMKernel
    assert type(kernel._fallback) is expected_fallback


@patch.object(
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    "is_supported",
    return_value=(True, None),
)
@patch.object(AiterFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch.object(TritonFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_fp8_block_generic_skinny_triton_fallback_preserves_e8m0_scales(
    platform_mock,
    _triton_supported,
    _aiter_supported,
    _skinny_supported,
):
    platform_mock._enum = PlatformEnum.ROCM
    platform_mock.is_rocm.return_value = True
    platform_mock.is_fp8_fnuz.return_value = False
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))

    with (
        patch.object(
            AiterFp8BlockLinearKernel,
            "can_implement",
            return_value=(False, "untuned"),
        ),
        patch.object(
            TritonFp8BlockLinearKernel,
            "can_implement",
            return_value=(True, None),
        ),
        set_current_vllm_config(config),
    ):
        kernel = init_fp8_linear_kernel(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(4096, 12288),
        )

    assert type(kernel) is RocmGfx1151SkinnyFp8BlockScaledMMKernel
    assert type(kernel._fallback) is TritonFp8BlockLinearKernel

    layer = _make_cpu_block_layer(n=4096, k=12288, scale_dtype=torch.float8_e8m0fnu)
    original_scale = layer.weight_scale_inv
    with patch.object(envs, "VLLM_ROCM_FP8_PADDING", False):
        kernel.process_weights_after_loading(layer)

    params = FP8BlockParams.from_layer(layer)
    assert params.block_scale.dtype == torch.float8_e8m0fnu
    assert params.block_scale.data_ptr() == original_scale.data_ptr()
    assert params.block_scale_attr == FP8BlockParams.WEIGHT_SCALE_INV


@patch.object(
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    "is_supported",
    return_value=(True, None),
)
@patch.object(AiterFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch.object(TritonFp8BlockLinearKernel, "is_supported", return_value=(True, None))
@patch("vllm.model_executor.kernels.linear.current_platform")
@pytest.mark.parametrize("m,expects_native", [(5, False), (6, False)])
def test_fp8_block_generic_skinny_triton_fallback_dispatches_with_e8m0_scales(
    platform_mock,
    _triton_supported,
    _aiter_supported,
    _skinny_supported,
    m,
    expects_native,
):
    platform_mock._enum = PlatformEnum.ROCM
    platform_mock.is_rocm.return_value = True
    platform_mock.is_fp8_fnuz.return_value = False
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))

    with (
        patch.object(
            AiterFp8BlockLinearKernel,
            "can_implement",
            return_value=(False, "untuned"),
        ),
        patch.object(
            TritonFp8BlockLinearKernel,
            "can_implement",
            return_value=(True, None),
        ),
        set_current_vllm_config(config),
    ):
        kernel = init_fp8_linear_kernel(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(4096, 12288),
        )

    assert type(kernel) is RocmGfx1151SkinnyFp8BlockScaledMMKernel
    assert type(kernel._fallback) is TritonFp8BlockLinearKernel

    layer = _make_cpu_block_layer(n=4096, k=12288, scale_dtype=torch.float8_e8m0fnu)
    with patch.object(envs, "VLLM_ROCM_FP8_PADDING", False):
        kernel.process_weights_after_loading(layer)

    params = FP8BlockParams.from_layer(layer)
    native_calls = []
    fallback_calls = []

    def traced_native(B, A, As, Bs, cu_count, **kwargs):
        native_calls.append((int(A.shape[0]), Bs.dtype))
        return _blockscale_reference_cpu(A, B, As, Bs)

    def traced_fallback(self, A, B, As, Bs):
        fallback_calls.append((int(A.shape[0]), Bs.dtype))
        return _blockscale_reference_cpu(A, B, As, Bs)

    with (
        patch.object(ops, "wvSplitKQBlockScale", traced_native),
        patch.object(
            TritonFp8BlockLinearKernel, "apply_block_scaled_mm", traced_fallback
        ),
    ):
        a, a_scale = _make_cpu_activation(m, 12288)
        actual = kernel.apply_block_scaled_mm(
            a, params.weight, a_scale, params.block_scale
        )

    expected = _blockscale_reference_cpu(a, params.weight, a_scale, params.block_scale)
    assert torch.equal(actual, expected)
    if expects_native:
        assert native_calls == [(m, torch.float32)]
        assert fallback_calls == []
    else:
        assert native_calls == []
        assert fallback_calls == [(m, torch.float8_e8m0fnu)]


def test_is_supported_is_abstract():
    """Test that is_supported() is properly defined as abstract."""
    for kernel_cls in (Fp8LinearKernel, Int8LinearKernel):
        assert issubclass(kernel_cls, ABC)
        assert "is_supported" in kernel_cls.__abstractmethods__


def test_cpu_kernel_implements_is_supported():
    """Test that CPUInt8LinearKernel implements is_supported() method."""
    assert hasattr(CPUInt8LinearKernel, "is_supported"), (
        "CPUInt8LinearKernel missing is_supported() method"
    )
    # Verify it's a classmethod by checking if it can be called with the class
    # and by checking the method type
    assert inspect.ismethod(CPUInt8LinearKernel.is_supported) or inspect.isfunction(
        CPUInt8LinearKernel.is_supported
    ), "CPUInt8LinearKernel.is_supported() should be a classmethod"
    # Verify it can be called as a classmethod
    result, reason = CPUInt8LinearKernel.is_supported()
    assert isinstance(result, bool), "is_supported() should return a bool"
    assert reason is None or isinstance(reason, str), "reason should be str or None"


def test_aiter_kernel_implements_is_supported():
    """Test that AiterInt8LinearKernel implements is_supported() method."""
    assert hasattr(AiterInt8LinearKernel, "is_supported"), (
        "AiterInt8LinearKernel missing is_supported() method"
    )
    # Verify it's a classmethod by checking if it can be called with the class
    # and by checking the method type
    assert inspect.ismethod(AiterInt8LinearKernel.is_supported) or inspect.isfunction(
        AiterInt8LinearKernel.is_supported
    ), "AiterInt8LinearKernel.is_supported() should be a classmethod"
    # Verify it can be called as a classmethod
    # (will return False on CPU, which is expected)
    result, reason = AiterInt8LinearKernel.is_supported()
    assert isinstance(result, bool), "is_supported() should return a bool"
    assert reason is None or isinstance(reason, str), "reason should be str or None"
    # On CPU, it should return False with a reason about requiring ROCm
    # This validates the method works correctly even on non-ROCm platforms


@pytest.mark.parametrize(
    ("is_static_input_scheme", "is_channelwise", "is_fused_module", "expected"),
    [
        # per-tensor activations x per-tensor weights
        (True, False, False, False),
        # per-tensor activations x per-channel weights
        (True, False, True, False),
        (True, True, False, False),
        (True, True, True, False),
        # per-token activations x per-tensor weights
        (False, False, False, False),
        # per-token activations x per-channel weights
        (False, False, True, True),
        (False, True, False, True),
        (False, True, True, True),
    ],
)
def test_aiter_int8_kernel_can_implement_scale_layouts(
    is_static_input_scheme, is_channelwise, is_fused_module, expected
):
    config = Int8LinearLayerConfig(
        is_static_input_scheme=is_static_input_scheme,
        is_channelwise=is_channelwise,
        input_symmetric=True,
        is_fused_module=is_fused_module,
    )
    can_impl, _ = AiterInt8LinearKernel.can_implement(config)
    assert can_impl is expected


def _make_compressed_tensors_per_tensor_int8_scheme():
    from compressed_tensors.quantization import QuantizationStrategy

    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Int8,
    )

    return CompressedTensorsW8A8Int8(
        strategy=QuantizationStrategy.TENSOR,
        is_static_input_scheme=False,
        input_symmetric=True,
    )


def _make_quark_per_tensor_int8_scheme():
    from vllm.model_executor.layers.quantization.quark.schemes.quark_w8a8_int8 import (
        QuarkW8A8Int8,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8DynamicTokenSym,
        kInt8StaticTensorSym,
    )

    return QuarkW8A8Int8(kInt8StaticTensorSym, kInt8DynamicTokenSym)


@pytest.mark.parametrize(
    "make_scheme",
    [
        _make_compressed_tensors_per_tensor_int8_scheme,
        _make_quark_per_tensor_int8_scheme,
    ],
    ids=["compressed_tensors", "quark"],
)
@pytest.mark.parametrize("output_partition_sizes", [[16, 32], [48]], ids=str)
@patch.object(TritonInt8LinearKernel, "is_supported", return_value=(True, None))
@patch.object(AiterInt8LinearKernel, "is_supported", return_value=(True, None))
@patch(
    "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1
)
@patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0)
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_aiter_int8_per_tensor_weight_selection_and_loading(
    platform_mock,
    _tp_rank,
    _tp_size,
    _aiter_supported,
    _triton_supported,
    output_partition_sizes,
    make_scheme,
):
    """Per-tensor weights x per-token activations through the scheme's own
    create_weights/process_weights_after_loading: AITER is selected only for
    fused modules, whose shard scales must become per-channel after loading."""
    platform_mock._enum = PlatformEnum.ROCM
    platform_mock.get_device_capability.return_value = None
    scheme = make_scheme()
    layer = torch.nn.Module()
    scheme.create_weights(
        layer,
        output_partition_sizes=output_partition_sizes,
        input_size_per_partition=32,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )

    is_fused = len(output_partition_sizes) > 1
    expected_kernel = AiterInt8LinearKernel if is_fused else TritonInt8LinearKernel
    assert type(scheme.kernel) is expected_kernel
    if not is_fused:
        return

    n = sum(output_partition_sizes)
    shard_scales = torch.tensor([0.5, 2.0])
    layer.weight.data.copy_(torch.ones(n, 32, dtype=torch.int8))
    layer.weight_scale.data.copy_(shard_scales)
    scheme.process_weights_after_loading(layer)

    # AiterInt8LinearKernel.apply_weights expects [K, N] weights and
    # one scale per output channel.
    assert layer.weight.shape == (32, n)
    assert layer.weight_scale.numel() == layer.weight.shape[1]
    expected = torch.repeat_interleave(
        shard_scales, torch.tensor(output_partition_sizes)
    )
    assert torch.equal(layer.weight_scale.flatten(), expected)


@pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Requires ROCm CDNA3+ with aiter",
)
@pytest.mark.parametrize(
    "scheme_kind",
    ["fbgemm_fp8", "modelopt_pc_pt", "online_reload"],
    ids=["fbgemm", "modelopt", "online_reload"],
)
@pytest.mark.parametrize(
    "target_kernel_name",
    [
        "AiterHipbMMPerTokenFp8LinearKernel",
        "AiterPreshuffledPerTokenFp8LinearKernel",
        "AiterPerTokenFp8LinearKernel",
    ],
    ids=["hipb_mm", "preshuffled", "per_token"],
)
def test_fbgemm_and_modelopt_fp8_select_aiter_ptpc_kernels_and_canonicalize_scales(
    scheme_kind: str,
    target_kernel_name: str,
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
):
    """FBGEMMFp8, ModelOpt PcPt, and Online fp8_per_channel direct reload must
    emit kFp8StaticChannelSym so all three AITER PTPC kernels select cleanly,
    canonicalize 1-D (N,) and 2-D scales, preserve 3-D activation shapes, and
    keep addresses across direct reloads.
    """
    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import ModelConfig
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.kernels.linear.fp8 import aiter as aiter_mod
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization import fbgemm_fp8 as fbgemm_mod
    from vllm.model_executor.layers.quantization import modelopt as modelopt_mod
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticChannelSym,
    )
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        finish_direct_reload,
        record_checkpoint_layout,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.utils.torch_utils import set_default_torch_dtype

    target_kernel = getattr(aiter_mod, target_kernel_name)
    is_hipb_mm = target_kernel is aiter_mod.AiterHipbMMPerTokenFp8LinearKernel
    device = torch.device("cuda")
    n_out, k_in = 128, 128

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR_HIPBMM", "1" if is_hipb_mm else "0")
    rocm_aiter_ops.refresh_env_variables()
    try:
        if not is_hipb_mm:
            monkeypatch.setattr(
                rocm_aiter_ops,
                "is_shuffled_per_token_w8a8_gemm_tuned",
                lambda n, k, dt: (
                    target_kernel is aiter_mod.AiterPreshuffledPerTokenFp8LinearKernel
                ),
            )
            monkeypatch.setattr(
                rocm_aiter_ops,
                "is_per_token_w8a8_gemm_tuned",
                lambda n, k, dt: (
                    target_kernel is aiter_mod.AiterPerTokenFp8LinearKernel
                ),
            )

        default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
        if scheme_kind == "fbgemm_fp8":
            quant_config = fbgemm_mod.FBGEMMFp8Config(
                ignore_list=[], input_scale_ub=1200.0
            )
        elif scheme_kind == "modelopt_pc_pt":
            quant_config = modelopt_mod.ModelOptFp8Config(
                quant_method="FP8_PER_CHANNEL_PER_TOKEN",
                is_checkpoint_fp8_serialized=True,
                kv_cache_quant_method=None,
                exclude_modules=[],
            )
        else:
            assert scheme_kind == "online_reload"
            monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
            quant_config = OnlineQuantizationConfig(
                QuantizationConfigArgs(linear="fp8_per_channel")
            )

        def _build_and_load(seed: int):
            with (
                override_parallel_groups(SingleRankGroup()),
                set_default_torch_dtype(torch.bfloat16),
                device,
            ):
                layer = ReplicatedLinear(
                    k_in,
                    n_out,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=quant_config,
                    prefix="proj",
                )
            method = layer.quant_method
            if scheme_kind == "fbgemm_fp8":
                assert isinstance(method, fbgemm_mod.FBGEMMFp8LinearMethod)
                selected = method.fp8_linear
                assert selected.config.weight_quant_key == kFp8StaticChannelSym
                assert layer.input_scale_ub.item() == 1200.0
                assert get_input_quant_key(layer) is None
                scale_shape = (n_out, 1)
            else:
                assert isinstance(method, modelopt_mod.ModelOptLinearMethod)
                assert method.spec.weight == kFp8StaticChannelSym
                selected = method.kernel
                assert get_input_quant_key(layer) == kFp8DynamicTokenSym
                scale_shape = (n_out,)
                if scheme_kind == "online_reload":
                    assert getattr(layer, "quantizes_on_load", False) is True
            assert type(selected) is target_kernel

            record_checkpoint_layout(layer)
            torch.manual_seed(seed)
            if scheme_kind == "online_reload":
                w_bf16 = torch.randn(
                    n_out, k_in, dtype=torch.bfloat16, device=device
                ) * 0.5 + (seed * 0.25)
                layer.weight.weight_loader(layer.weight, w_bf16)
                assert layer.weight_scale.shape == (n_out,)
                w_ckpt = layer.weight.detach().clone()
                ws_ckpt = layer.weight_scale.detach().clone()
            else:
                w_ckpt = (torch.randn(n_out, k_in, device=device) * 0.5).to(
                    torch.float8_e4m3fn
                )
                ws_ckpt = torch.linspace(
                    0.1, 1.0, n_out, dtype=torch.float32, device=device
                ).reshape(scale_shape) + (seed * 0.25)
                layer.weight.weight_loader(layer.weight, w_ckpt)
                layer.weight_scale.weight_loader(layer.weight_scale, ws_ckpt)
            process_weights_after_loading(
                layer, default_vllm_config.model_config, device
            )
            return layer, w_ckpt, ws_ckpt

        layer, _, ws_cold = _build_and_load(seed=0)
        expected_scale_shape = (1, n_out) if is_hipb_mm else (n_out, 1)
        assert layer.weight_scale.shape == expected_scale_shape
        assert layer.weight_scale.is_contiguous()
        scale_multiplier = 2.0 if current_platform.is_fp8_fnuz() else 1.0
        torch.testing.assert_close(
            layer.weight_scale.flatten(),
            ws_cold.flatten() * scale_multiplier,
            rtol=0,
            atol=0,
        )
        if is_hipb_mm:
            assert layer.weight.shape == (k_in, n_out)
            assert not layer.weight.is_contiguous()

        seen_bs_shapes: list[tuple[int, ...]] = []

        def _make_fake_gemm(n_dim: int):
            def _gemm(a, b, _as, bs, _bias, dt):
                seen_bs_shapes.append(tuple(bs.shape))
                return torch.zeros(
                    (a.shape[0], b.shape[n_dim]), dtype=dt, device=a.device
                )

            return _gemm

        monkeypatch.setattr(rocm_aiter_ops, "hipb_mm_fp8", _make_fake_gemm(1))
        for op_name in ("preshuffled_per_token_w8a8_gemm", "w8a8_gemm"):
            monkeypatch.setattr(rocm_aiter_ops, op_name, _make_fake_gemm(0))
        x_3d = torch.ones((2, 4, k_in), dtype=torch.bfloat16, device=device)
        out_3d, _ = layer(x_3d)
        out_apply_3d = layer.quant_method.apply(layer, x_3d)
        assert out_3d.shape == (2, 4, n_out)
        assert out_apply_3d.shape == (2, 4, n_out)
        assert seen_bs_shapes == [expected_scale_shape, expected_scale_shape]

        cold_w_ptr = layer.weight.data_ptr()
        cold_ws_ptr = layer.weight_scale.data_ptr()

        begin_direct_reload(layer)
        torch.manual_seed(1)
        if scheme_kind == "online_reload":
            w_bf16_new = (
                torch.randn(n_out, k_in, dtype=torch.bfloat16, device=device) * 0.5
                + 0.25
            )
            layer.weight.weight_loader(layer.weight, w_bf16_new)
        else:
            w_new = (torch.randn(n_out, k_in, device=device) * 0.5).to(
                torch.float8_e4m3fn
            )
            ws_new = (
                torch.linspace(
                    0.1, 1.0, n_out, dtype=torch.float32, device=device
                ).reshape(ws_cold.shape)
                + 0.25
            )
            layer.weight.weight_loader(layer.weight, w_new)
            layer.weight_scale.weight_loader(layer.weight_scale, ws_new)
        finish_direct_reload(layer, default_vllm_config.model_config, device)

        fresh_layer, _, _ = _build_and_load(seed=1)
        assert layer.weight.data_ptr() == cold_w_ptr
        assert layer.weight_scale.data_ptr() == cold_ws_ptr
        assert layer.weight_scale.shape == expected_scale_shape
        assert layer.weight_scale.is_contiguous()
        assert torch.equal(
            layer.weight.contiguous().view(torch.uint8),
            fresh_layer.weight.contiguous().view(torch.uint8),
        )
        assert torch.equal(layer.weight_scale, fresh_layer.weight_scale)
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def test_cpu_kernel_accepts_all_configs():
    """Test that CPUInt8LinearKernel accepts all config combinations."""
    configs = [
        Int8LinearLayerConfig(
            is_channelwise=False,
            is_static_input_scheme=True,
            input_symmetric=True,
        ),
        Int8LinearLayerConfig(
            is_channelwise=True,
            is_static_input_scheme=False,
            input_symmetric=False,
        ),
    ]

    for config in configs:
        can_impl, reason = CPUInt8LinearKernel.can_implement(config)
        assert can_impl, f"CPUInt8LinearKernel should accept config {config}: {reason}"


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "int8_scaled_mm_with_quant"),
    reason="int8_scaled_mm_with_quant is not built",
)
def test_cpu_sgl_int8_linear_accepts_3d_input():
    """The SGL int8 path must accept B x T x D activations (Whisper encoder)."""
    N, K = 64, 128
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randint(-127, 128, (N, K), dtype=torch.int8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.rand(N, 1) * 0.01 + 1e-3, requires_grad=False
    )
    layer.bias = torch.nn.Parameter(
        torch.randn(N, dtype=torch.bfloat16), requires_grad=False
    )
    config = Int8LinearLayerConfig(
        is_channelwise=True,
        is_static_input_scheme=False,
        input_symmetric=True,
    )
    kernel = CPUInt8LinearKernel(
        config,
        ("weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"),
    )
    kernel.process_weights_for_sgl(layer)
    kernel.linear_method = kernel._apply_weights_sgl

    x = torch.randn(2, 3, K, dtype=torch.bfloat16)
    out = kernel.apply_weights(layer, x, layer.bias)
    ref = kernel.apply_weights(layer, x.reshape(-1, K), layer.bias)

    assert out.shape == (2, 3, N)
    torch.testing.assert_close(out, ref.reshape(2, 3, N), rtol=0, atol=0)


class OOTInt8LinearKernel(Int8LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: Int8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pass


@patch("vllm.model_executor.kernels.linear.current_platform")
def test_register_oot_linear_kernel(platform_mock):
    """Test that the linear kernel registration works correctly."""
    platform_mock._enum = PlatformEnum.OOT
    register_linear_kernel(OOTInt8LinearKernel, PlatformEnum.OOT, "int8")

    kernel = init_int8_linear_kernel(True, True, True, "module")

    assert isinstance(kernel, OOTInt8LinearKernel), (
        "init_int8_linear_kernel should return an instance of the registered kernel"
    )


class OOTFp8BlockLinearKernel(Fp8BlockLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        pass


@patch("vllm.model_executor.kernels.linear.current_platform")
def test_register_oot_fp8_block_linear_kernel(platform_mock, default_vllm_config):
    """Test that block-scaled FP8 kernel registration works correctly."""
    platform_mock._enum = PlatformEnum.OOT
    register_linear_kernel(OOTFp8BlockLinearKernel, PlatformEnum.OOT, "fp8_block")

    kernel = init_fp8_linear_kernel(
        activation_quant_key=kFp8Dynamic128Sym,
        weight_quant_key=kFp8Static128BlockSym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(128, 128),
    )

    assert isinstance(kernel, OOTFp8BlockLinearKernel), (
        "init_fp8_linear_kernel should return an instance of the registered kernel"
    )


@pytest.mark.parametrize(
    "possible_kernels", [_POSSIBLE_KERNELS, _POSSIBLE_NVFP4_KERNELS]
)
def test_humming_priority_only_reorders_humming_and_marlin(possible_kernels):
    """Preferring Humming must not demote Marlin below unrelated kernels."""
    kernels = possible_kernels[PlatformEnum.CUDA]
    original = list(kernels)

    assert prioritize_humming(kernels, compute_capability=80) == original

    names = [k.__name__ for k in prioritize_humming(kernels, compute_capability=90)]
    humming = next(i for i, name in enumerate(names) if "Humming" in name)
    assert "Marlin" in names[humming + 1]
    del names[humming]
    assert names == [k.__name__ for k in original if "Humming" not in k.__name__]
    assert kernels == original


def _stub_xpu_ops(monkeypatch, native_fp8: bool) -> None:
    # vllm._xpu_ops needs vllm_xpu_kernels, so stub only that module entry
    # (avoid patch.dict(sys.modules), which would evict unrelated lazy imports).
    monkeypatch.setitem(
        sys.modules,
        "vllm._xpu_ops",
        MagicMock(
            xpu_ops=MagicMock(supports_fp8_compute=MagicMock(return_value=native_fp8))
        ),
    )


@pytest.mark.skipif(
    kFp8StaticTensorSym.dtype != torch.float8_e4m3fn,
    reason="XPU FP8 linear kernels require float8_e4m3fn QuantKeys",
)
@pytest.mark.parametrize("backend", ["auto", "xpu", "xpu_woq"])
@pytest.mark.parametrize("native_fp8", [False, True])
@pytest.mark.parametrize("block", [False, True])
@patch("vllm.model_executor.kernels.linear.fp8.xpu.current_platform")
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_xpu_fp8_kernel_preference(
    platform_mock, xpu_platform_mock, monkeypatch, block, native_fp8, backend
):
    """Xe3p (native FP8) uses W8A8; other XPUs use weight-only W8A16 by default
    and allow --linear-backend=xpu to select W8A8.
    """
    for mock_p in (platform_mock, xpu_platform_mock):
        mock_p._enum = PlatformEnum.XPU
        mock_p.is_xpu.return_value = True

    act_key, w_key = (
        (kFp8Dynamic128Sym, kFp8Static128BlockSym)
        if block
        else (kFp8StaticTensorSym, kFp8StaticTensorSym)
    )
    config = VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
    _stub_xpu_ops(monkeypatch, native_fp8)

    def init_kernel():
        return init_fp8_linear_kernel(
            activation_quant_key=act_key,
            weight_quant_key=w_key,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(128, 128),
        )

    with set_current_vllm_config(config):
        if native_fp8 and backend == "xpu_woq":
            with pytest.raises(ValueError, match="without native FP8"):
                init_kernel()
            return
        kernel = init_kernel()

    use_w8a8 = native_fp8 or backend == "xpu"
    if block:
        expected = XPUFp8BlockLinearKernel if use_w8a8 else XPUFp8W8A16BlockLinearKernel
    else:
        expected = XPUW8A8Fp8LinearKernel if use_w8a8 else XPUW8A16Fp8LinearKernel
    assert type(kernel) is expected


@pytest.mark.skipif(
    kFp8StaticTensorSym.dtype != torch.float8_e4m3fn,
    reason="XPU FP8 linear kernels require float8_e4m3fn QuantKeys",
)
@pytest.mark.parametrize("block", [False, True])
@patch("vllm.model_executor.kernels.linear.fp8.xpu.current_platform")
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_xpu_fp8_fallback_to_w8a8(platform_mock, xpu_platform_mock, monkeypatch, block):
    """Non-Xe3p falls back to W8A8 when W8A16 cannot run (strict mode or fp32)."""
    for mock_p in (platform_mock, xpu_platform_mock):
        mock_p._enum = PlatformEnum.XPU
        mock_p.is_xpu.return_value = True
    act_key, w_key = (
        (kFp8Dynamic128Sym, kFp8Static128BlockSym)
        if block
        else (kFp8StaticTensorSym, kFp8StaticTensorSym)
    )
    expected = XPUFp8BlockLinearKernel if block else XPUW8A8Fp8LinearKernel

    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    _stub_xpu_ops(monkeypatch, False)
    with set_current_vllm_config(config):
        monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
        kernel = init_fp8_linear_kernel(
            activation_quant_key=act_key,
            weight_quant_key=w_key,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=(128, 128),
        )
        assert type(kernel) is expected

        if block:
            monkeypatch.delenv("VLLM_STRICT_QUANT_SCHEME", raising=False)
            kernel = init_fp8_linear_kernel(
                activation_quant_key=act_key,
                weight_quant_key=w_key,
                input_dtype=torch.float32,
                out_dtype=torch.float32,
                weight_shape=(128, 128),
            )
            assert type(kernel) is XPUFp8BlockLinearKernel


@pytest.mark.parametrize(
    "kernel_config,requested",
    [
        (KernelConfig(), False),
        (KernelConfig(linear_backend="cutlass"), False),
        (KernelConfig(linear_backend="deep_gemm"), True),
        (
            KernelConfig(linear_backend_per_quant={"fp8_block_w8a8": "deep_gemm"}),
            True,
        ),
        (KernelConfig(linear_backend_per_quant={"fp8_w8a8": "deep_gemm"}), False),
        (
            KernelConfig(
                linear_backend="deep_gemm",
                linear_backend_per_quant={"fp8_block_w8a8": "cutlass"},
            ),
            False,
        ),
    ],
)
def test_deep_gemm_fp8_linear_requested(kernel_config, requested):
    assert is_deep_gemm_fp8_linear_requested(kernel_config) is requested
