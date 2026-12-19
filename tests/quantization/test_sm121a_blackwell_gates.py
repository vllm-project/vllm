# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable tests for Blackwell capability gates (SM100, SM120, SM121)."""

from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel
from vllm.model_executor.kernels.linear.mxfp4.flashinfer import (
    FlashInferMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.marlin import (
    MarlinMxFp4LinearKernel,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    CutlassExpertsFp4,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _flashinfer_mxfp8_quantize,
    _mxfp8_e4m3_quantize_impl,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability, PlatformEnum


@contextmanager
def mock_cuda_capability(cap: DeviceCapability | None, *, is_cuda: bool = True):
    """Patch current_platform capability predicates on CPU without a GPU."""
    enum_val = PlatformEnum.CUDA if is_cuda else PlatformEnum.ROCM

    def _has_cc(capability: tuple[int, int] | int, device_id: int = 0) -> bool:
        if cap is None:
            return False
        if isinstance(capability, tuple):
            return cap >= capability
        return cap.to_int() >= capability

    def _is_cc(capability: tuple[int, int] | int, device_id: int = 0) -> bool:
        if cap is None:
            return False
        if isinstance(capability, tuple):
            return cap == capability
        return cap.to_int() == capability

    def _is_family(capability: int, device_id: int = 0) -> bool:
        if cap is None:
            return False
        return (cap.to_int() // 10) == (capability // 10)

    with (
        patch.object(current_platform, "_enum", enum_val),
        patch.object(current_platform, "get_device_capability", return_value=cap),
        patch.object(current_platform, "has_device_capability", side_effect=_has_cc),
        patch.object(current_platform, "is_device_capability", side_effect=_is_cc),
        patch.object(
            current_platform,
            "is_device_capability_family",
            side_effect=_is_family,
        ),
    ):
        yield


def _make_moe_config(in_dtype: torch.dtype = torch.bfloat16) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=256,
        num_local_experts=8,
        num_logical_experts=8,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=in_dtype,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
    )


@pytest.mark.parametrize(
    "cap,expected_supported",
    [
        (DeviceCapability(10, 0), True),
        (DeviceCapability(10, 3), True),
        (DeviceCapability(12, 0), False),
        (DeviceCapability(12, 1), False),
        (DeviceCapability(9, 0), False),
    ],
)
def test_mxfp4_flashinfer_cutedsl_gate_excludes_sm12x(
    cap: DeviceCapability, expected_supported: bool
):
    """FlashInferMxFp4LinearKernel uses backend='cute-dsl' (SM10x tcgen05 only).

    SM120 (RTX 5090/5060 Ti) and SM121 (DGX Spark GB10) must reject it so
    auto-selection falls through to SM12x-compatible MXFP4 kernels.
    """
    with (
        mock_cuda_capability(cap),
        patch(
            "vllm.model_executor.kernels.linear.mxfp4.flashinfer.has_flashinfer_cutedsl",
            return_value=True,
        ),
    ):
        ok, _ = FlashInferMxFp4LinearKernel.is_supported()
        assert ok is expected_supported


def test_mxfp4_linear_falls_back_to_marlin_on_sm121():
    with (
        mock_cuda_capability(DeviceCapability(12, 1)),
        patch(
            "vllm.model_executor.kernels.linear.mxfp4.flashinfer.has_flashinfer_cutedsl",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value="auto",
        ),
        patch.object(
            MarlinMxFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            MarlinMxFp4LinearKernel, "can_implement", return_value=(True, None)
        ),
    ):
        kernel = init_mxfp4_linear_kernel(activation_quant_key=kMxfp4Dynamic)
        assert isinstance(kernel, MarlinMxFp4LinearKernel)


def test_mxfp8_quantize_requires_cutedsl_and_cuda_before_import():
    _flashinfer_mxfp8_quantize.cache_clear()
    try:
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        with (
            mock_cuda_capability(DeviceCapability(12, 1)),
            patch("vllm.utils.flashinfer.has_flashinfer_cutedsl", return_value=False),
        ):
            assert _flashinfer_mxfp8_quantize() is None
            xq, xs = _mxfp8_e4m3_quantize_impl(x, is_sf_swizzled_layout=False)
            assert xq.shape == (4, 64)
            assert xq.dtype == torch.float8_e4m3fn
            assert xs.shape == (4, 2)

        _flashinfer_mxfp8_quantize.cache_clear()
        with (
            mock_cuda_capability(DeviceCapability(10, 0), is_cuda=False),
            patch("vllm.utils.flashinfer.has_flashinfer_cutedsl", return_value=True),
        ):
            assert _flashinfer_mxfp8_quantize() is None
    finally:
        _flashinfer_mxfp8_quantize.cache_clear()


def test_nvfp4_moe_sm121_bfloat16_and_float16_fallback():
    bf16_cfg = _make_moe_config(torch.bfloat16)
    fp16_cfg = _make_moe_config(torch.float16)

    with (
        mock_cuda_capability(DeviceCapability(12, 1)),
        patch(
            "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe.has_flashinfer_cutlass_fused_moe",
            return_value=False,
        ),
    ):
        ok_bf16, _ = CutlassExpertsFp4.is_supported_config(
            CutlassExpertsFp4,
            bf16_cfg,
            kNvfp4Static,
            kNvfp4Dynamic,
            mk.FusedMoEActivationFormat.Standard,
        )
        assert ok_bf16 is True

        ok_fp16, reason_fp16 = CutlassExpertsFp4.is_supported_config(
            CutlassExpertsFp4,
            fp16_cfg,
            kNvfp4Static,
            kNvfp4Dynamic,
            mk.FusedMoEActivationFormat.Standard,
        )
        assert ok_fp16 is False
        assert "bfloat16" in (reason_fp16 or "")

        backend_bf16, cls_bf16 = select_nvfp4_moe_backend(
            bf16_cfg, kNvfp4Static, kNvfp4Dynamic
        )
        assert backend_bf16 == NvFp4MoeBackend.VLLM_CUTLASS
        assert cls_bf16 is CutlassExpertsFp4

        backend_fp16, cls_fp16 = select_nvfp4_moe_backend(
            fp16_cfg, kNvfp4Static, kNvfp4Dynamic
        )
        assert backend_fp16 == NvFp4MoeBackend.MARLIN
        assert cls_fp16 is MarlinExperts
