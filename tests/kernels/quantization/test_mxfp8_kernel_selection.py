# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP8 linear kernel selection logic (CPU-only)

Run `pytest tests/kernels/quantization/test_mxfp8_kernel_selection.py`.
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import (
    AiterFlyDSLMxfp8LinearKernel,
    AiterTritonMxfp8LinearKernel,
    EmulationMxfp8LinearKernel,
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
    FlashInferTrtllmMxfp8LinearKernel,
    HummingMxfp8LinearKernel,
    MarlinMxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
    RocmDotScaledMxfp8LinearKernel,
    TorchMxFp8LinearKernel,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.layers.quantization.quark.schemes.quark_ocp_mx import (
    QuarkOCP_MX,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.platforms import PlatformEnum
from vllm.platforms.interface import DeviceCapability

pytestmark = pytest.mark.cpu_test

# Kernels backed by FlashInfer mm_mxfp8, which requires N, K >= 128 and
# K % 32 == 0.
_MM_MXFP8_KERNELS = [
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
]

_SUPPORTED_SHAPE = (4096, 4096)
# (N, K): N < 128, K < 128, K % 32 != 0.
_UNSUPPORTED_SHAPES = [(64, 4096), (4096, 64), (4096, 4112)]

# (N, K) with N < 128 or K < 128, which only Marlin runs.
_MARLIN_ONLY_SHAPES = [(32, 256), (64, 256), (96, 256), (256, 64)]
# (N, K): N <= 0, K <= 0, K % 32 != 0.
_MARLIN_UNSUPPORTED_SHAPES = [(0, 256), (256, 0), (256, 100)]

_SELECTION_CASES = [
    (100, (128, 128), FlashInferCutedslMxfp8LinearKernel),
    (100, (130, 256), FlashInferCutedslMxfp8LinearKernel),
    (103, (128, 128), FlashInferCutedslMxfp8LinearKernel),
    (103, (130, 256), FlashInferCutedslMxfp8LinearKernel),
    (120, (128, 128), FlashInferCutlassMxfp8LinearKernel),
    (120, (130, 256), MarlinMxfp8LinearKernel),
    (121, (128, 128), FlashInferCutlassMxfp8LinearKernel),
    (121, (130, 256), MarlinMxfp8LinearKernel),
    *[
        (capability, shape, MarlinMxfp8LinearKernel)
        for capability in (100, 103, 120, 121)
        for shape in _MARLIN_ONLY_SHAPES
    ],
]


@pytest.mark.parametrize("kernel_cls", _MM_MXFP8_KERNELS)
def test_mm_mxfp8_kernels_accept_supported_shape(kernel_cls):
    config = Mxfp8LinearLayerConfig(weight_shape=_SUPPORTED_SHAPE)
    can_implement, reason = kernel_cls.can_implement(config)
    assert can_implement, reason


@pytest.mark.parametrize("kernel_cls", _MM_MXFP8_KERNELS)
@pytest.mark.parametrize("weight_shape", _UNSUPPORTED_SHAPES)
def test_mm_mxfp8_kernels_reject_unsupported_shape(kernel_cls, weight_shape):
    config = Mxfp8LinearLayerConfig(weight_shape=weight_shape)
    can_implement, reason = kernel_cls.can_implement(config)
    assert not can_implement
    assert reason


@pytest.mark.parametrize("weight_shape", _MARLIN_UNSUPPORTED_SHAPES)
def test_marlin_mxfp8_rejects_unsupported_shape(weight_shape):
    config = Mxfp8LinearLayerConfig(weight_shape=weight_shape)
    can_implement, reason = MarlinMxfp8LinearKernel.can_implement(config)
    assert not can_implement
    assert reason


@contextmanager
def _patch_cuda_platform(capability: int):
    """Patch the platform so kernel selection runs as on a CUDA GPU with the
    given compute capability. The FlashInfer and Marlin kernels report as
    supported, CuTe-DSL only on SM100/103."""
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.platforms.current_platform.get_device_capability",
            return_value=DeviceCapability(capability // 10, capability % 10),
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_device_capability_family",
            side_effect=lambda cap, device_id=0: cap // 10 == capability // 10,
        ),
        patch.object(
            FlashInferCutedslMxfp8LinearKernel,
            "is_supported",
            return_value=(capability in (100, 103), None),
        ),
        patch.object(
            FlashInferCutlassMxfp8LinearKernel,
            "is_supported",
            return_value=(True, None),
        ),
        patch.object(
            MarlinMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
    ):
        platform._enum = PlatformEnum.CUDA
        yield


@pytest.mark.parametrize(
    ("capability", "expected"),
    [(100, True), (103, True), (120, False), (121, False)],
)
def test_cutlass_mxfp8_requires_aligned_n_only_on_sm12x(capability, expected):
    """(130, 256) passes the generic mm_mxfp8 limits. Only the SM12x CUTLASS
    backend needs N % 32 == 0, so SM100/103 must keep accepting it."""
    config = Mxfp8LinearLayerConfig(weight_shape=(130, 256))
    with _patch_cuda_platform(capability):
        can_implement, _ = FlashInferCutlassMxfp8LinearKernel.can_implement(config)
    assert can_implement == expected


@pytest.mark.parametrize(
    ("capability", "weight_shape", "expected_kernel_cls"), _SELECTION_CASES
)
def test_init_mxfp8_linear_kernel(capability, weight_shape, expected_kernel_cls):
    """A layer that mm_mxfp8 cannot handle must fall through to the next
    kernel in the CUDA priority list instead of being selected and failing
    in apply_weights."""
    with _patch_cuda_platform(capability):
        kernel = init_mxfp8_linear_kernel(weight_shape=weight_shape)

    assert isinstance(kernel, expected_kernel_cls)
    assert kernel.config == Mxfp8LinearLayerConfig(weight_shape=weight_shape)


@pytest.mark.parametrize(
    ("capability", "linear_backend", "expected_kernel_cls"),
    [
        (80, "auto", EmulationMxfp8LinearKernel),
        (90, "auto", HummingMxfp8LinearKernel),
        (100, "auto", EmulationMxfp8LinearKernel),
        (100, "flashinfer_cutedsl", EmulationMxfp8LinearKernel),
    ],
)
def test_batch_invariance_selects_batch_invariant_kernel(
    monkeypatch, capability, linear_backend, expected_kernel_cls
):
    """Marlin (SM80 default) and FlashInfer (SM100 default) tile by row count,
    so VLLM_BATCH_INVARIANT must not select them, even when requested. SM90
    must keep Humming, its default, instead of falling to Emulation."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with (
        _patch_cuda_platform(capability),
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value=linear_backend,
        ),
        patch(
            "vllm.model_executor.layers.quantization.utils.humming.priority."
            "prefers_humming",
            return_value=capability == 90,
        ),
        patch.object(
            HummingMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
        # The real one probes the device through the Humming library.
        patch.object(
            HummingMxfp8LinearKernel, "executed_activation_key", return_value=None
        ),
    ):
        kernel = init_mxfp8_linear_kernel(weight_shape=_SUPPORTED_SHAPE)

    assert type(kernel) is expected_kernel_cls


# (N, K) that the patched AITER config lookup reports as tuned.
_AITER_TUNED_SHAPE = (1536, 6144)


@contextmanager
def _patch_rocm_platform(linear_backend: str = "auto"):
    """Patch the platform so kernel selection runs as on a CDNA4 GPU under
    `linear_backend`. AITER Triton and the native MXFP8 kernel report as
    supported, AITER FlyDSL as not; AITER has tuned configs only for
    _AITER_TUNED_SHAPE."""
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value=linear_backend,
        ),
        patch.object(
            AiterFlyDSLMxfp8LinearKernel, "is_supported", return_value=(False, "")
        ),
        patch.object(
            AiterTritonMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            RocmDotScaledMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.aiter.rocm_aiter_ops."
            "is_triton_gemm_afp8wfp8_tuned",
            side_effect=lambda n, k: (n, k) == _AITER_TUNED_SHAPE,
        ),
    ):
        platform._enum = PlatformEnum.ROCM
        yield


@pytest.mark.parametrize(
    ("weight_shape", "expected_kernel_cls"),
    [
        (_AITER_TUNED_SHAPE, AiterTritonMxfp8LinearKernel),
        ((1056, 4128), RocmDotScaledMxfp8LinearKernel),
    ],
)
def test_init_mxfp8_linear_kernel_rocm(weight_shape, expected_kernel_cls):
    """AITER is preferred on ROCm only for the (N, K) it has tuned configs for;
    every other shape falls through to the native dot_scaled kernel."""
    with _patch_rocm_platform():
        kernel = init_mxfp8_linear_kernel(weight_shape=weight_shape)

    assert isinstance(kernel, expected_kernel_cls)


def test_init_mxfp8_linear_kernel_rocm_monokernel():
    """--monokernel reads the checkpoint's 32x32 block scales, so a tuned shape
    stays on the native kernel, which keeps them."""
    with (
        _patch_rocm_platform(),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.aiter._monokernel_enabled",
            return_value=True,
        ),
    ):
        kernel = init_mxfp8_linear_kernel(weight_shape=_AITER_TUNED_SHAPE)

    assert isinstance(kernel, RocmDotScaledMxfp8LinearKernel)


def test_aiter_mxfp8_not_supported_when_batch_invariant():
    """The tuned decode configs split K, so batch-invariant runs must use a
    different kernel."""
    with (
        patch("vllm.model_executor.kernels.linear.mxfp8.aiter.current_platform") as p,
        patch("vllm.model_executor.kernels.linear.mxfp8.aiter.envs") as envs,
    ):
        p.is_rocm.return_value = True
        p.supports_mx.return_value = True
        envs.VLLM_BATCH_INVARIANT = True
        is_supported, reason = AiterTritonMxfp8LinearKernel.is_supported()
    assert not is_supported
    assert reason is not None and "batch invariant" in reason


_AITER_FLYDSL_TUNED_SHAPE = (2560, 6144)
_AITER_FLYDSL_UNTUNED_SHAPE = (4992, 6144)


@contextmanager
def _patch_rocm_gfx950(linear_backend: str = "auto"):
    """Patch the platform so kernel selection runs as on gfx950 with AITER
    linear enabled and AITER MXFP8 configs tuned for `_AITER_FLYDSL_TUNED_SHAPE`."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear import (
        AiterFlyDSLMxfp8LinearKernel,
        RocmDotScaledMxfp8LinearKernel,
    )

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            patch("vllm.model_executor.kernels.linear.current_platform") as platform,
            patch(
                "vllm.model_executor.kernels.linear._get_linear_backend",
                return_value=linear_backend,
            ),
            patch(
                "vllm.model_executor.kernels.linear.mxfp8.aiter.current_platform"
            ) as aiter_platform,
            patch.object(rocm_aiter_ops, "is_linear_enabled", return_value=True),
            patch.object(
                rocm_aiter_ops,
                "is_mxfp8_bpreshuffle_gemm_tuned",
                side_effect=lambda n, k: (n, k) == _AITER_FLYDSL_TUNED_SHAPE,
            ),
            patch.object(
                RocmDotScaledMxfp8LinearKernel,
                "is_supported",
                return_value=(True, None),
            ),
            patch.object(
                AiterTritonMxfp8LinearKernel, "is_supported", return_value=(True, None)
            ),
            patch.object(
                rocm_aiter_ops, "is_triton_gemm_afp8wfp8_tuned", return_value=False
            ),
        ):
            platform._enum = PlatformEnum.ROCM
            aiter_platform.is_rocm.return_value = True
            aiter_platform.supports_mx.return_value = True
            yield AiterFlyDSLMxfp8LinearKernel, RocmDotScaledMxfp8LinearKernel
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize(
    ("linear_backend", "untuned_cls"),
    [("auto", RocmDotScaledMxfp8LinearKernel), ("aiter", AiterTritonMxfp8LinearKernel)],
)
def test_rocm_mxfp8_aiter_flydsl_claims_only_tuned_shapes(
    monkeypatch, linear_backend, untuned_cls
):
    """AITER FlyDSL takes the tuned (N, K); an untuned one falls through to the
    native kernel, or to AITER Triton under --linear-backend=aiter."""
    with _patch_rocm_gfx950(linear_backend) as (aiter_cls, triton_cls):
        tuned = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_TUNED_SHAPE)
        untuned = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_UNTUNED_SHAPE)
    assert type(tuned) is aiter_cls
    assert type(untuned) is untuned_cls


def test_rocm_mxfp8_aiter_flydsl_off_under_batch_invariance(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with _patch_rocm_gfx950() as (_, triton_cls):
        kernel = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_TUNED_SHAPE)
    assert type(kernel) is triton_cls


def test_rocm_mxfp8_aiter_flydsl_rejects_non_bf16_and_bmm(monkeypatch):
    with _patch_rocm_gfx950() as (aiter_cls, triton_cls):
        bmm = Mxfp8LinearLayerConfig(
            weight_shape=_AITER_FLYDSL_TUNED_SHAPE, bmm_batch_size=2
        )
        assert not aiter_cls.can_implement(bmm)[0]
        torch.set_default_dtype(torch.float16)
        kernel = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_TUNED_SHAPE)
    assert type(kernel) is triton_cls


def test_rocm_mxfp8_aiter_flydsl_tuned_lookup_failure_is_untuned():
    """A failing AITER tuned-config lookup reports the shape as untuned
    instead of failing kernel selection."""
    import sys

    from vllm._aiter_ops import rocm_aiter_ops

    fake = MagicMock()
    fake.get_mxscale_bpreshuffle_config.side_effect = KeyError("gfx")
    lookup = rocm_aiter_ops.is_mxfp8_bpreshuffle_gemm_tuned.__wrapped__
    with (
        patch.dict(sys.modules, {"aiter.ops.gemm_op_a8w8": fake}),
        patch("vllm._aiter_ops.current_platform") as platform,
    ):
        platform.is_rocm.return_value = True
        assert lookup(*_AITER_FLYDSL_TUNED_SHAPE) is False


@pytest.mark.parametrize("activation_key", [None, kMxfp8Dynamic])
def test_quark_mxfp8_preserves_activation_precision(activation_key, dist_init):
    """A weight-only Quark layer must not acquire FP8 activations on SM100."""
    scheme = QuarkOCP_MX(kMxfp8Static, activation_key)
    layer = torch.nn.Module()
    with _patch_cuda_platform(100):
        scheme.create_weights(
            layer,
            output_partition_sizes=[128],
            input_size_per_partition=128,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
    expected = (
        MarlinMxfp8LinearKernel
        if activation_key is None
        else FlashInferCutedslMxfp8LinearKernel
    )
    assert isinstance(scheme.ocp_mx_linear, expected)


@pytest.mark.parametrize("capability", [100, 103, 120, 121])
def test_mxfp8_weight_only_skips_activation_quantization(capability):
    with _patch_cuda_platform(capability):
        kernel = init_mxfp8_linear_kernel(
            weight_shape=(128, 128), activation_quant_key=None
        )
    assert isinstance(kernel, MarlinMxfp8LinearKernel)


def test_mxfp8_weight_only_emulation_fallback(monkeypatch):
    monkeypatch.setenv(
        "VLLM_DISABLED_KERNELS",
        "MarlinMxfp8LinearKernel,FlashInferCutedslMxfp8LinearKernel,"
        "FlashInferCutlassMxfp8LinearKernel,B12xMxfp8LinearKernel",
    )
    with _patch_cuda_platform(100):
        kernel = init_mxfp8_linear_kernel(
            weight_shape=(128, 128), activation_quant_key=None
        )
    assert isinstance(kernel, EmulationMxfp8LinearKernel)


@pytest.mark.parametrize(
    ("backend", "kernel_cls"),
    [
        ("flashinfer_cutlass", FlashInferCutlassMxfp8LinearKernel),
        ("flashinfer_cutedsl", FlashInferCutedslMxfp8LinearKernel),
        ("flashinfer_trtllm", FlashInferTrtllmMxfp8LinearKernel),
        ("humming", HummingMxfp8LinearKernel),
        ("torch", TorchMxFp8LinearKernel),
    ],
)
def test_mxfp8_weight_only_rejects_forced_w8a8_backend(backend, kernel_cls):
    config = VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
    with (
        set_current_vllm_config(config),
        _patch_cuda_platform(100),
        patch.object(kernel_cls, "is_supported", return_value=(True, None)),
        pytest.raises(ValueError, match="quantization scheme"),
    ):
        init_mxfp8_linear_kernel(weight_shape=(128, 128), activation_quant_key=None)


@pytest.mark.parametrize("weight_shape", [(130, 256), (64, 512), (4096, 4096)])
def test_trtllm_mxfp8_accepts_supported_shape(weight_shape):
    config = Mxfp8LinearLayerConfig(weight_shape=weight_shape)
    can_implement, reason = FlashInferTrtllmMxfp8LinearKernel.can_implement(config)
    assert can_implement, reason


@pytest.mark.parametrize(
    ("weight_shape", "bmm_batch_size", "reason_substr"),
    [
        ((4096, 1152), None, "divisible by 256"),
        ((4096, 128), None, "divisible by 256"),
        ((0, 256), None, "positive N and K"),
        ((256, 0), None, "positive N and K"),
        ((256, 256), 8, "batched GEMM"),
    ],
)
def test_trtllm_mxfp8_rejects_unsupported_shape(
    weight_shape, bmm_batch_size, reason_substr
):
    config = Mxfp8LinearLayerConfig(
        weight_shape=weight_shape, bmm_batch_size=bmm_batch_size
    )
    can_implement, reason = FlashInferTrtllmMxfp8LinearKernel.can_implement(config)
    assert not can_implement
    assert reason is not None and reason_substr in reason


def test_trtllm_mxfp8_auto_skips_unaligned_k(monkeypatch):
    """When higher-priority kernels are disabled, a layer with K % 256 != 0
    must skip FlashInferTrtllmMxfp8LinearKernel instead of failing later in
    process_weights_after_loading."""
    monkeypatch.setenv(
        "VLLM_DISABLED_KERNELS",
        "FlashInferCutedslMxfp8LinearKernel,"
        "FlashInferCutlassMxfp8LinearKernel,"
        "B12xMxfp8LinearKernel,"
        "MarlinMxfp8LinearKernel,"
        "EmulationMxfp8LinearKernel,"
        "HummingMxfp8LinearKernel",
    )
    with (
        _patch_cuda_platform(103),
        patch.object(
            FlashInferTrtllmMxfp8LinearKernel,
            "is_supported",
            return_value=(True, None),
        ),
        patch.object(
            TorchMxFp8LinearKernel,
            "is_supported",
            return_value=(True, None),
        ),
    ):
        kernel_aligned = init_mxfp8_linear_kernel(weight_shape=(4096, 1024))
        kernel_unaligned = init_mxfp8_linear_kernel(weight_shape=(4096, 1152))

    assert isinstance(kernel_aligned, FlashInferTrtllmMxfp8LinearKernel)
    assert isinstance(kernel_unaligned, TorchMxFp8LinearKernel)


def test_trtllm_mxfp8_forced_backend_fails_fast_on_unaligned_k():
    """--linear-backend flashinfer_trtllm must fail at kernel selection when
    K is not divisible by 256 instead of crashing after weight loading."""
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="flashinfer_trtllm"))
    with (
        set_current_vllm_config(config),
        _patch_cuda_platform(103),
        patch.object(
            FlashInferTrtllmMxfp8LinearKernel,
            "is_supported",
            return_value=(True, None),
        ),
    ):
        kernel = init_mxfp8_linear_kernel(weight_shape=(4096, 1024))
        assert isinstance(kernel, FlashInferTrtllmMxfp8LinearKernel)

        with pytest.raises(ValueError, match="divisible by 256"):
            init_mxfp8_linear_kernel(weight_shape=(4096, 1152))
