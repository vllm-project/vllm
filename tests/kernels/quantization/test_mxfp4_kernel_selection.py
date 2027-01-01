# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP4 linear kernel selection logic (CPU-only).

Run `pytest tests/kernels/quantization/test_mxfp4_kernel_selection.py`.
"""

import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.kernels.linear import (
    AiterGfx942Mxfp4LinearKernel,
    AiterMxfp4LinearKernel,
    EmulationMxfp4LinearKernel,
    FlashInferMxFp4LinearKernel,
    HummingMxFp4LinearKernel,
    MarlinMxFp4LinearKernel,
    MxFp4LinearKernel,
    MxFp4LinearLayerConfig,
    Rdna3W4A8MxFp4LinearKernel,
    Rdna4Mxfp4EmulationLinearKernel,
    Rdna4Mxfp4LinearKernel,
    XPUMxFp4LinearKernel,
    init_mxfp4_linear_kernel,
    register_linear_kernel,
)
from vllm.model_executor.kernels.linear.mxfp4.rdna4.config_selector import choose_config
from vllm.model_executor.layers.quantization.utils import quant_utils
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    quant_dequant_mxfp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kInt8Dynamic32Sym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Dynamic,
    kMxfp6E3M2Dynamic,
)
from vllm.platforms import PlatformEnum, current_platform

pytestmark = pytest.mark.cpu_test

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


@pytest.mark.parametrize(
    ("m", "mode", "lds_bytes", "engine", "stages"),
    [
        (1, "e5m2", 65536, "register", None),
        (256, "grouped", 65536, "register", None),
        (256, "e5m2", 65536, "hybrid", 2),
        (256, "e5m2", 16384, "hybrid", 1),
        (256, "e5m2", 1024, "register", None),
    ],
)
def test_rdna4_flydsl_selection(m, mode, lds_bytes, engine, stages):
    config = choose_config(m, 4096, 4096, mode, lds_size_bytes=lds_bytes)
    assert config["engine"] == engine
    assert config.get("stages") == stages
    assert ("k_unroll" in config) == (engine == "register")


@pytest.mark.parametrize("has_static_input_scale", [False, True])
def test_flydsl_static_fp8_requires_checkpoint_input_scale(has_static_input_scale):
    config = MxFp4LinearLayerConfig(
        activation_quant_key=kFp8StaticTensorSym,
        has_static_input_scale=has_static_input_scale,
    )
    supported, reason = Rdna4Mxfp4LinearKernel.can_implement(config)
    assert supported == has_static_input_scale
    if not supported:
        assert reason is not None and "requires a checkpoint input_scale" in reason


@pytest.mark.parametrize("explicit", [False, True])
def test_flydsl_rejects_weight_only_mxfp4(explicit):
    config = MxFp4LinearLayerConfig(activation_override_is_set=explicit)
    assert not Rdna4Mxfp4LinearKernel.can_implement(config)[0]
    assert not Rdna4Mxfp4LinearKernel._supports_quant_scheme(kMxfp4Static, None)
    assert Rdna4Mxfp4LinearKernel.executed_activation_key(None) is None


@pytest.mark.parametrize("mode", ["unavailable", "disabled", "emulation"])
def test_quark_w4a8_rdna4_activation_override(monkeypatch, mode):
    from vllm.config.quantization import QuantSpec, layer_target_spec_scope
    from vllm.model_executor.kernels import linear
    from vllm.model_executor.kernels.linear.mxfp4 import emulation, rdna4_flydsl
    from vllm.model_executor.layers.quantization.quark.schemes import (
        quark_w4a8_mxfp4_fp8 as quark,
    )

    backend = "emulation" if mode == "emulation" else "auto"
    disabled = [Rdna4Mxfp4LinearKernel.__name__] if mode == "disabled" else []
    monkeypatch.setattr(envs, "VLLM_DISABLED_KERNELS", disabled)
    monkeypatch.setattr(current_platform, "_enum", PlatformEnum.ROCM)
    monkeypatch.setattr(current_platform, "supports_mx", lambda: False)
    monkeypatch.setattr(linear, "_get_linear_backend", lambda **kw: backend)
    monkeypatch.setattr(rdna4_flydsl, "has_quark", lambda: True)
    monkeypatch.setattr(emulation, "has_quark", lambda: True)
    monkeypatch.setattr(quark, "is_aiter_found_and_supported", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        MagicMock(on_rdna4=lambda: True, get_cdna_version=lambda: 0),
    )
    with (
        patch.object(
            Rdna4Mxfp4LinearKernel,
            "is_supported",
            return_value=(mode != "unavailable", None),
        ),
        patch.object(
            Rdna3W4A8MxFp4LinearKernel, "is_supported", return_value=(False, None)
        ),
        patch.object(
            AiterMxfp4LinearKernel, "is_supported", return_value=(False, None)
        ),
    ):
        # The checkpoint's static FP8 scheme retains Quark's own emulation.
        scheme = quark.QuarkW4A8_MXFP4_FP8(kFp8StaticTensorSym)
        assert scheme.kernel is None and not scheme.use_aiter_kernel

        with layer_target_spec_scope(QuantSpec(activation=kFp8DynamicTokenSym)):
            scheme = quark.QuarkW4A8_MXFP4_FP8(kFp8StaticTensorSym)
            assert isinstance(scheme.kernel, Rdna4Mxfp4EmulationLinearKernel)

        with layer_target_spec_scope(QuantSpec(activation=None)):
            scheme = quark.QuarkW4A8_MXFP4_FP8(kFp8StaticTensorSym)
            assert isinstance(scheme.kernel, EmulationMxfp4LinearKernel)
            assert scheme.kernel.config.activation_quant_key is None

        with (
            layer_target_spec_scope(QuantSpec(activation=kInt8Dynamic32Sym)),
            pytest.raises(ValueError, match="Failed to find a kernel"),
        ):
            quark.QuarkW4A8_MXFP4_FP8(kFp8StaticTensorSym)


def test_quark_w4a8_cdna_keeps_aiter(monkeypatch):
    from vllm.config.quantization import QuantSpec, layer_target_spec_scope
    from vllm.model_executor.layers.quantization.quark.schemes import (
        quark_w4a8_mxfp4_fp8 as quark,
    )

    monkeypatch.setattr(current_platform, "_enum", PlatformEnum.ROCM)
    monkeypatch.setattr(current_platform, "supports_mx", lambda: True)
    monkeypatch.setattr(quark, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        MagicMock(on_rdna4=lambda: False, get_cdna_version=lambda: 0),
    )
    with layer_target_spec_scope(QuantSpec(activation=kFp8DynamicTokenSym)):
        scheme = quark.QuarkW4A8_MXFP4_FP8(kFp8StaticTensorSym)
        assert scheme.kernel is None and scheme.use_aiter_kernel


@pytest.mark.parametrize(
    "linear_backend, expected",
    [
        ("auto", EmulationMxfp4LinearKernel),
        ("aiter", AiterGfx942Mxfp4LinearKernel),
    ],
)
def test_gfx942_native_kernel_is_opt_in(monkeypatch, linear_backend, expected):
    from vllm.model_executor.kernels import linear
    from vllm.model_executor.kernels.linear.mxfp4 import aiter_gfx942, emulation

    monkeypatch.setattr(current_platform, "_enum", PlatformEnum.ROCM)
    monkeypatch.setattr(current_platform, "supports_mx", lambda: False)
    monkeypatch.setattr(linear, "_get_linear_backend", lambda **kw: linear_backend)
    monkeypatch.setattr(aiter_gfx942, "has_quark", lambda: True)
    monkeypatch.setattr(emulation, "has_quark", lambda: True)
    monkeypatch.setitem(
        sys.modules, "vllm.platforms.rocm", MagicMock(on_rdna4=lambda: False)
    )
    monkeypatch.setattr(
        AiterGfx942Mxfp4LinearKernel, "is_supported", lambda *a: (True, None)
    )
    assert type(init_mxfp4_linear_kernel(kMxfp4Dynamic)) is expected


def test_gfx942_native_kernel_takes_dynamic_mxfp4_only(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp4 import aiter_gfx942

    monkeypatch.setattr(aiter_gfx942, "has_quark", lambda: True)
    for key, supported in ((kMxfp4Dynamic, True), (None, False)):
        config = MxFp4LinearLayerConfig(activation_quant_key=key)
        assert AiterGfx942Mxfp4LinearKernel.can_implement(config)[0] is supported


def test_flydsl_converts_implicit_mxfp4_activations_only():
    config = MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    supported, reason = Rdna4Mxfp4LinearKernel.can_implement(config)
    assert supported, reason
    assert Rdna4Mxfp4LinearKernel.executed_activation_key(kMxfp4Dynamic) == (
        kFp8DynamicTokenSym
    )

    explicit_config = MxFp4LinearLayerConfig(
        activation_quant_key=kMxfp4Dynamic, activation_override_is_set=True
    )
    supported, _ = Rdna4Mxfp4LinearKernel.can_implement(explicit_config)
    assert not supported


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


def test_emulation_per_token_fp8_requires_rdna4():
    rdna4 = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_rdna4

        rdna4 = on_rdna4()
    assert not EmulationMxfp4LinearKernel._supports_quant_scheme(
        kMxfp4Static, kFp8DynamicTokenSym
    )
    assert Rdna4Mxfp4EmulationLinearKernel._supports_quant_scheme(
        kMxfp4Static, kFp8DynamicTokenSym
    )
    is_supported, reason = Rdna4Mxfp4EmulationLinearKernel.is_supported()
    assert is_supported == rdna4, reason
    if not rdna4:
        assert reason is not None and "RDNA4" in reason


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


@pytest.mark.parametrize("dequant_at_load", [False, True])
def test_gfx942_native_kernel_leaves_other_shapes_to_emulation(
    monkeypatch, dequant_at_load
):
    """VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD still applies to them."""
    from vllm.model_executor.kernels.linear.mxfp4 import aiter_gfx942, emulation

    monkeypatch.setattr(aiter_gfx942, "has_quark", lambda: True)
    monkeypatch.setattr(emulation, "has_quark", lambda: True)
    monkeypatch.setattr(
        AiterGfx942Mxfp4LinearKernel, "is_supported", lambda *a: (True, None)
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.asm.gemm_a16w4_mxfp4",
        MagicMock(gemm_a16w4_mxfp4_supports=lambda n, k: False),
    )
    config = MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    native = AiterGfx942Mxfp4LinearKernel(config)
    native.fallback.quant_dequant_func = lambda x: x * 0.5
    layer = _make_emulation_layer()
    dequantized = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    x = torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16)

    with (
        patch.object(envs, "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", dequant_at_load),
        patch.object(emulation, "dequant_mxfp4", return_value=dequantized) as dequant,
    ):
        native.process_weights_after_loading(layer)
        assert dequant.call_count == int(dequant_at_load)
        outputs = [native.apply_weights(layer, x) for _ in range(2)]

    assert dequant.call_count == (1 if dequant_at_load else 2)
    assert layer.weight.dtype == (torch.bfloat16 if dequant_at_load else torch.uint8)
    expected = torch.nn.functional.linear(x * 0.5, dequantized)
    for output in outputs:
        assert torch.equal(output, expected)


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
    def _supports_quant_scheme(cls, weight_key, activation_key):
        return weight_key == kMxfp4Static and activation_key in (
            kMxfp4Dynamic,
            kFp8StaticTensorSym,
        )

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

    for activation_key in (kMxfp4Dynamic, kFp8StaticTensorSym):
        kernel = init_mxfp4_linear_kernel(activation_key)
        assert isinstance(kernel, OOTMxFp4LinearKernel)
        assert kernel.config.activation_quant_key == activation_key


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
