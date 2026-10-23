# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP4 linear kernels and CPU FP8/MXFP4 MoE selection.

Run `pytest tests/kernels/quantization/test_mxfp4_kernel_selection.py`.
"""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.experts.cpu_moe as cpu_moe
import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_moe_oracle
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config.quantization import QuantSpec, layer_target_spec_scope
from vllm.model_executor.kernels.linear import (
    AiterMxfp4LinearKernel,
    EmulationMxfp4LinearKernel,
    FlashInferMxFp4LinearKernel,
    HummingMxFp4LinearKernel,
    MarlinMxFp4LinearKernel,
    MxFp4LinearKernel,
    MxFp4LinearLayerConfig,
    Rdna3W4A8MxFp4LinearKernel,
    XPUMxFp4LinearKernel,
    init_mxfp4_linear_kernel,
    register_linear_kernel,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
    CPUExpertsFp8,
    CPUExpertsFp8W8A8,
    CPUExpertsMxfp4,
    CPUExpertsMxfp4W4A8,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w4a4_mxfp4,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import (  # noqa: E501
    CompressedTensorsW4A4Mxfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.mxfp4 import (
    GptOssMxfp4MoEMethod,
    Mxfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.utils import quant_utils
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    quant_dequant_mxfp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kInt8Dynamic32Sym,
    kMxfp4Dynamic,
    kMxfp6E2M3Dynamic,
    kMxfp6E3M2Dynamic,
)
from vllm.platforms import PlatformEnum

pytestmark = pytest.mark.cpu_test


@pytest.mark.skipif(
    not CPUExpertsFp8W8A8._supports_current_device(),
    reason="native AMX-FP8 required",
)
def test_cpu_fp8_w8a8_declares_executed_activation(monkeypatch, default_vllm_config):
    """W8A8 must not inherit the weight-only parent's activation contract."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    config.routing_method = RoutingMethodType.Renormalize
    assert select_fp8_moe_backend(
        config, kFp8Static128BlockSym, kFp8DynamicTokenSym
    ) == (Fp8MoeBackend.CPU_W8A8, CPUExpertsFp8W8A8)


@pytest.mark.skipif(
    not CPUExpertsMxfp4._supports_current_device(),
    reason="CPU AMX MoE required",
)
def test_cpu_mxfp4_explicit_null_selects_bf16(default_vllm_config):
    """An explicit BF16 override must win over the CPU automatic preference."""
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    config.routing_method = RoutingMethodType.Default
    with layer_target_spec_scope(QuantSpec(activation=None)):
        assert select_mxfp4_moe_backend(config) == (
            Mxfp4MoeBackend.CPU,
            CPUExpertsMxfp4,
        )


# Kernels that quantize activations themselves (true W4A4): they require an
# explicit MXFP4-dynamic activation key.
_TRUE_W4A4_KERNELS = [
    FlashInferMxFp4LinearKernel,
    XPUMxFp4LinearKernel,
    AiterMxfp4LinearKernel,
]

# Weight-only (A16) kernels: they never quantize activations. They still accept
# MXFP4 activation keys as an intentional compatibility fallback.
_WEIGHT_ONLY_KERNELS = [MarlinMxFp4LinearKernel]


def _make_emulation_layer():
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.ones((2, 2), dtype=torch.uint8), False),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(torch.ones((2, 1), dtype=torch.uint8), False),
    )
    return layer


def test_can_implement_is_abstract():
    """Test that can_implement()/is_supported() are properly defined."""
    assert hasattr(MxFp4LinearKernel, "can_implement")
    assert hasattr(MxFp4LinearKernel, "is_supported")


@pytest.mark.parametrize("kernel_cls", _TRUE_W4A4_KERNELS)
def test_true_w4a4_kernels_accept_dynamic_mxfp4_activation(kernel_cls):
    config = MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    can_implement, reason = kernel_cls.can_implement(config)
    assert can_implement, reason


@pytest.mark.parametrize("kernel_cls", _TRUE_W4A4_KERNELS)
def test_true_w4a4_kernels_reject_unset_activation(kernel_cls):
    """None means weight-only/unquantized activations, not dynamic MXFP4."""
    config = MxFp4LinearLayerConfig()
    can_implement, reason = kernel_cls.can_implement(config)
    assert not can_implement
    assert reason


@pytest.mark.parametrize("kernel_cls", _TRUE_W4A4_KERNELS)
def test_true_w4a4_kernels_reject_explicit_non_mxfp4_activation(kernel_cls):
    """FlashInfer/XPU/Aiter quantize activations to MXFP4 internally, so an
    explicit request for a different activation format must be rejected."""
    config = MxFp4LinearLayerConfig(activation_quant_key=kMxfp6E3M2Dynamic)
    can_implement, reason = kernel_cls.can_implement(config)
    assert not can_implement
    assert reason


@pytest.mark.parametrize("kernel_cls", _WEIGHT_ONLY_KERNELS)
@pytest.mark.parametrize("activation_quant_key", [None, kMxfp4Dynamic])
@patch("vllm.model_executor.kernels.linear.current_platform")
def test_weight_only_kernels_accept_unquantized_or_mxfp4_activation(
    platform_mock, kernel_cls, activation_quant_key
):
    """Marlin never quantizes activations, so an unset activation key, or one
    that already describes MXFP4-shaped data, is tolerated. When an
    activation key is explicitly set, selection must warn that the kernel runs
    it unquantized, since these kernels are weight-only (A16)."""
    platform_mock._enum = PlatformEnum.CUDA
    with (
        patch.dict(
            "vllm.model_executor.kernels.linear._POSSIBLE_MXFP4_KERNELS",
            {PlatformEnum.CUDA: [kernel_cls]},
        ),
        patch.object(kernel_cls, "is_supported", return_value=(True, None)),
        patch(f"{quant_utils.__name__}.logger.warning_once") as warning_once,
    ):
        kernel = init_mxfp4_linear_kernel(activation_quant_key=activation_quant_key)
    assert isinstance(kernel, kernel_cls)

    if activation_quant_key is None:
        warning_once.assert_not_called()
    else:
        warning_once.assert_called_once()
        assert "activations as unquantized" in warning_once.call_args.args[1]


@pytest.mark.parametrize("kernel_cls", _WEIGHT_ONLY_KERNELS)
def test_weight_only_kernels_reject_non_mxfp4_activation(kernel_cls):
    config = MxFp4LinearLayerConfig(activation_quant_key=kMxfp6E3M2Dynamic)
    can_implement, reason = kernel_cls.can_implement(config)
    assert not can_implement
    assert reason


@pytest.mark.parametrize(
    "activation_quant_key",
    [None, kMxfp4Dynamic, kMxfp6E3M2Dynamic, kMxfp6E2M3Dynamic],
)
def test_emulation_kernel_accepts_any_config(activation_quant_key, monkeypatch):
    """EmulationMxfp4LinearKernel is the universal fallback: it must accept
    every supported activation format."""
    # `EmulationMxfp4LinearKernel.can_implement` gates on `has_quark()`,
    # which we are not testing here.
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.emulation.has_quark",
        lambda: True,
    )
    config = MxFp4LinearLayerConfig(activation_quant_key=activation_quant_key)
    with patch(
        "vllm.model_executor.kernels.linear._get_linear_backend",
        return_value="emulation",
    ):
        can_implement, reason = EmulationMxfp4LinearKernel.can_implement(config)
    assert can_implement, reason


def test_emulation_kernel_derives_quant_dequant_func_from_config(monkeypatch):
    """quant_dequant_func must be derived purely from the config's activation
    QuantKey, not set externally."""
    # `EmulationMxfp4LinearKernel.can_implement` gates on `has_quark()`,
    # which we are not testing here.
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.emulation.has_quark",
        lambda: True,
    )
    with patch(
        "vllm.model_executor.kernels.linear._get_linear_backend",
        return_value="emulation",
    ):
        weight_only_config = MxFp4LinearLayerConfig()
        kernel = EmulationMxfp4LinearKernel(weight_only_config)
        x = torch.randn(4)
        # identity for weight-only
        assert torch.equal(kernel.quant_dequant_func(x), x)

        w4a4_config = MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
        kernel = EmulationMxfp4LinearKernel(w4a4_config)
        assert kernel.quant_dequant_func is quant_dequant_mxfp4


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_emulation_kernel_dequantizes_at_load_and_keeps_activation_qdq(
    dtype, monkeypatch
):
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.emulation.has_quark",
        lambda: True,
    )
    kernel = EmulationMxfp4LinearKernel(
        MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    )
    kernel.quant_dequant_func = MagicMock(side_effect=lambda x: x * 0.5)
    layer = _make_emulation_layer()
    dequantized = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    x = torch.tensor([[2.0, 4.0]], dtype=dtype)

    with (
        patch.object(envs, "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", True),
        patch(
            "vllm.model_executor.kernels.linear.mxfp4.emulation.dequant_mxfp4",
            return_value=dequantized,
        ) as dequant,
    ):
        kernel.process_weights_after_loading(layer)
        actual = kernel.apply_weights(layer, x)

    expected = torch.nn.functional.linear(x * 0.5, dequantized.to(dtype))
    torch.testing.assert_close(actual, expected)
    dequant.assert_called_once()
    kernel.quant_dequant_func.assert_called_once_with(x)
    assert layer.weight.dtype == torch.bfloat16
    assert layer.weight.device == dequantized.device
    assert not layer.weight.requires_grad
    assert layer.weight_scale is not None
    assert not layer.weight_scale.requires_grad


def test_emulation_kernel_opt_out_dequantizes_per_invocation(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.emulation.has_quark",
        lambda: True,
    )
    kernel = EmulationMxfp4LinearKernel(
        MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    )
    kernel.quant_dequant_func = MagicMock(side_effect=lambda x: x * 0.5)
    layer = _make_emulation_layer()
    dequantized = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    x = torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16)

    with (
        patch.object(envs, "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", False),
        patch(
            "vllm.model_executor.kernels.linear.mxfp4.emulation.dequant_mxfp4",
            return_value=dequantized,
        ) as dequant,
    ):
        kernel.process_weights_after_loading(layer)
        dequant.assert_not_called()
        first = kernel.apply_weights(layer, x)
        second = kernel.apply_weights(layer, x)

    expected = torch.nn.functional.linear(x * 0.5, dequantized)
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)
    assert dequant.call_count == 2
    assert kernel.quant_dequant_func.call_count == 2
    assert layer.weight.dtype == torch.uint8
    assert layer.weight_scale is not None


def test_aiter_kernel_is_supported_requires_native_mx_support():
    """AiterMxfp4LinearKernel must not be selected on platforms without
    native MX compute, even if AITER itself is importable."""
    with patch(
        "vllm.model_executor.kernels.linear.mxfp4.aiter.current_platform.supports_mx",
        return_value=False,
    ):
        is_supported, reason = AiterMxfp4LinearKernel.is_supported()
    assert not is_supported
    assert reason


@pytest.mark.parametrize("linear_backend", ["auto", "marlin"])
def test_batch_invariance_selects_batch_invariant_kernel(monkeypatch, linear_backend):
    """Marlin (the default without FlashInfer or an SM90 device) tiles by row
    count, so VLLM_BATCH_INVARIANT must not select it, even when requested."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value=linear_backend,
        ),
        # Otherwise an SM90 host ranks Humming first without the filter.
        patch(
            "vllm.model_executor.layers.quantization.utils.humming.priority."
            "prefers_humming",
            return_value=False,
        ),
        patch.object(
            FlashInferMxFp4LinearKernel, "is_supported", return_value=(False, "")
        ),
        patch.object(
            MarlinMxFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            HummingMxFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        # The real ones import the Humming library, which may not be installed.
        patch.object(
            HummingMxFp4LinearKernel, "_supports_quant_scheme", return_value=True
        ),
        patch.object(
            HummingMxFp4LinearKernel, "can_implement", return_value=(True, None)
        ),
        patch.object(
            HummingMxFp4LinearKernel,
            "executed_activation_key",
            return_value=kMxfp4Dynamic,
        ),
    ):
        platform._enum = PlatformEnum.CUDA
        kernel = init_mxfp4_linear_kernel(activation_quant_key=kMxfp4Dynamic)

    assert type(kernel) is HummingMxFp4LinearKernel


def test_batch_invariance_on_rocm_skips_rdna3_w4a8(monkeypatch):
    """The RDNA3 W4A8 kernel switches GEMMs at M = 8, so VLLM_BATCH_INVARIANT
    must not select it. AITER stays on its batch-invariant path."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value="auto",
        ),
        patch.object(
            Rdna3W4A8MxFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            Rdna3W4A8MxFp4LinearKernel, "can_implement", return_value=(True, None)
        ),
        patch.object(AiterMxfp4LinearKernel, "is_supported", return_value=(True, None)),
    ):
        platform._enum = PlatformEnum.ROCM
        kernel = init_mxfp4_linear_kernel(activation_quant_key=kMxfp4Dynamic)
        assert type(kernel) is AiterMxfp4LinearKernel

        with pytest.raises(ValueError, match="Failed to find a kernel"):
            init_mxfp4_linear_kernel(activation_quant_key=kInt8Dynamic32Sym)


class OOTMxFp4LinearKernel(MxFp4LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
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
def test_init_mxfp4_linear_kernel_dispatches_to_registered_kernel(platform_mock):
    """init_mxfp4_linear_kernel should select a registered kernel that
    reports itself as supported, and construct it with a fresh config."""
    platform_mock._enum = PlatformEnum.OOT
    register_linear_kernel(OOTMxFp4LinearKernel, PlatformEnum.OOT, "mxfp4")

    kernel = init_mxfp4_linear_kernel(activation_quant_key=kMxfp4Dynamic)

    assert isinstance(kernel, OOTMxFp4LinearKernel)
    assert kernel.config == MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)


class UnsupportedMxFp4LinearKernel(MxFp4LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return False, "never supported"

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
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
def test_init_mxfp4_linear_kernel_raises_when_no_kernel_matches(platform_mock):
    platform_mock._enum = PlatformEnum.UNSPECIFIED
    register_linear_kernel(
        UnsupportedMxFp4LinearKernel, PlatformEnum.UNSPECIFIED, "mxfp4"
    )

    with pytest.raises(ValueError, match="Failed to find a kernel"):
        init_mxfp4_linear_kernel()


@pytest.mark.parametrize(
    "method_cls",
    [GptOssMxfp4MoEMethod, Mxfp4MoEMethod, CompressedTensorsW4A4Mxfp4MoEMethod],
)
@pytest.mark.parametrize(
    "activation_override,native_supported,in_dtype,tp_size,use_fp8",
    [
        pytest.param(None, True, torch.bfloat16, 1, True, id="automatic"),
        pytest.param(kFp8DynamicTokenSym, True, torch.bfloat16, 2, True, id="w4a8-tp2"),
        pytest.param(None, False, torch.bfloat16, 1, False, id="automatic-no-native"),
        pytest.param(
            kFp8DynamicTokenSym, True, torch.float16, 1, False, id="input-dtype"
        ),
    ],
)
def test_cpu_mxfp4_fp8_selection(
    monkeypatch,
    method_cls,
    activation_override,
    native_supported,
    in_dtype,
    tp_size,
    use_fp8,
):
    monkeypatch.setattr(CPUExpertsMxfp4, "_supports_current_device", lambda: True)
    monkeypatch.setattr(cpu_moe.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(
        cpu_moe,
        "cpu_native_fp8_supported",
        lambda dtype: native_supported and dtype == torch.float8_e4m3fn,
    )
    monkeypatch.setattr(
        mxfp4_moe_oracle,
        "_get_priority_backends_for_gpt_oss",
        lambda: [Mxfp4MoeBackend.CPU, Mxfp4MoeBackend.CPU_MXFP4_FP8],
    )
    monkeypatch.setattr(
        mxfp4_moe_oracle, "_user_moe_activation_override", lambda: activation_override
    )
    config = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=32,
        intermediate_size=32,
        in_dtype=in_dtype,
        activation=MoEActivation.SWIGLUOAI,
    )
    config.routing_method = RoutingMethodType.Default
    config.moe_parallel_config = replace(config.moe_parallel_config, tp_size=tp_size)
    method = method_cls(config)
    expected = (
        (Mxfp4MoeBackend.CPU_MXFP4_FP8, CPUExpertsMxfp4W4A8)
        if use_fp8
        else (Mxfp4MoeBackend.CPU, CPUExpertsMxfp4)
    )
    assert (method.mxfp4_backend, method.experts_cls) == expected

    if method_cls is CompressedTensorsW4A4Mxfp4MoEMethod and use_fp8 and tp_size == 1:
        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(layer, 4, 32, 32, in_dtype)
        with (
            patch.object(
                compressed_tensors_moe_w4a4_mxfp4,
                "convert_weight_to_mxfp4_moe_kernel_format",
                side_effect=lambda **kw: (
                    kw["w13_weight"],
                    kw["w2_weight"],
                    kw["w13_weight_scale"],
                    kw["w2_weight_scale"],
                    None,
                    None,
                ),
            ) as convert_mock,
            patch.object(
                compressed_tensors_moe_w4a4_mxfp4,
                "prepare_moe_fp4_layer_for_marlin",
            ) as marlin_mock,
            patch.object(
                compressed_tensors_moe_w4a4_mxfp4,
                "make_mxfp4_moe_kernel",
                return_value=MagicMock(),
            ),
        ):
            method.process_weights_after_loading(layer)
        convert_mock.assert_called_once()
        assert convert_mock.call_args.kwargs["mxfp4_backend"] == (
            Mxfp4MoeBackend.CPU_MXFP4_FP8
        )
        marlin_mock.assert_not_called()

    if (
        method_cls is Mxfp4MoEMethod
        and activation_override == kFp8DynamicTokenSym
        and native_supported
        and in_dtype is torch.bfloat16
    ):
        monkeypatch.setattr(
            mxfp4_moe_oracle, "_user_moe_activation_override", lambda: None
        )
        declared = method_cls(config, activation_key=activation_override)
        assert (declared.mxfp4_backend, declared.experts_cls) == expected


def test_cpu_mxfp4_experts_reject_expert_parallel(monkeypatch):
    monkeypatch.setattr(CPUExpertsMxfp4, "_supports_current_device", lambda: True)
    monkeypatch.setattr(cpu_moe.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(cpu_moe, "cpu_native_fp8_supported", lambda dtype: True)
    monkeypatch.setattr(
        mxfp4_moe_oracle,
        "_get_priority_backends_for_gpt_oss",
        lambda: [Mxfp4MoeBackend.CPU, Mxfp4MoeBackend.CPU_MXFP4_FP8],
    )
    monkeypatch.setattr(mxfp4_moe_oracle, "_user_moe_activation_override", lambda: None)
    config = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=32,
        intermediate_size=32,
        activation=MoEActivation.SWIGLUOAI,
    )
    config.routing_method = RoutingMethodType.Default
    config.moe_parallel_config = replace(
        config.moe_parallel_config, use_ep=True, ep_size=2
    )

    with pytest.raises(NotImplementedError, match="No MXFP4 MoE backend supports"):
        select_mxfp4_moe_backend(config)


@pytest.mark.parametrize(
    "hidden_dim,intermediate_size,in_dtype,native_supported,use_fp8",
    [
        pytest.param(128, 128, torch.bfloat16, True, True, id="native-w8a8"),
        pytest.param(128, 128, torch.bfloat16, False, False, id="no-native-fp8"),
        pytest.param(128, 128, torch.float16, True, False, id="activation-dtype"),
        pytest.param(160, 128, torch.bfloat16, True, False, id="hidden-dimension"),
        pytest.param(
            128, 160, torch.bfloat16, True, False, id="intermediate-dimension"
        ),
    ],
)
def test_cpu_fp8_w8a8_selection_falls_back_when_unsupported(
    monkeypatch,
    default_vllm_config,
    hidden_dim,
    intermediate_size,
    in_dtype,
    native_supported,
    use_fp8,
):
    monkeypatch.setattr(cpu_moe.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(
        cpu_moe,
        "cpu_native_fp8_supported",
        lambda dtype: native_supported and dtype == torch.float8_e4m3fn,
    )
    monkeypatch.setattr(
        CPUExpertsFp8,
        "_supports_current_device",
        staticmethod(lambda: True),
    )
    config = make_dummy_moe_config(
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_size,
        in_dtype=in_dtype,
    )
    config.routing_method = RoutingMethodType.Renormalize

    backend, experts_cls = select_fp8_moe_backend(
        config, kFp8Static128BlockSym, kFp8Dynamic128Sym
    )

    expected = (
        (Fp8MoeBackend.CPU_W8A8, CPUExpertsFp8W8A8)
        if use_fp8
        else (Fp8MoeBackend.CPU, CPUExpertsFp8)
    )
    assert (backend, experts_cls) == expected
