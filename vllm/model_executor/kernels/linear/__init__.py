# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""This module re-exports linear kernel implementations to provide a
stable import interface during an ongoing reorganization. Upcoming
PRs will remove the scaled_mm and mixed_precision subdirectories
and reorganize kernels by provider (aiter, cutlass, flashinfer, etc.)
rather than by precision type. By centralizing exports here, we
minimize the need to update imports across other modules when the
internal structure changes. If you are adding a new kernel selector
or kernel implementation, add it to this __init__.py to maintain
import stability.
"""

from collections.abc import Callable
from typing import Any, TypeVar

import torch

import vllm.envs as envs
from vllm.config.quantization import PhaseSpec, QuantizationConfigArgs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.base import (
    LinearKernel,
    LinearKernelOracle,
    MMLinearKernel,
    MMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.conch import (
    ConchLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.cpu import (
    CPUWNA16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.cutlass import (
    CutlassW4A8LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.dynamic_4bit import (
    Dynamic4bitLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.exllama import (
    ExllamaLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.humming import (
    HummingLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.machete import (
    MacheteLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.rdna3_w4a16 import (
    RDNA3W4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
    RDNAHybridW4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.rdna_w8a16 import (
    RDNAW8A16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
    TritonW4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.xpu import (
    XPUW4A8IntLinearKernel,
    XPUwNa16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.zentorch import (
    ZentorchWNA16LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4 import (
    MxFp4LinearKernel,
    MxFp4LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp4.aiter import (
    AiterMxfp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.b12x import (
    B12xMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.emulation import (
    EmulationMxfp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.flashinfer import (
    FlashInferMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.humming import (
    HummingMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.marlin import (
    MarlinMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.pytorch import (
    TorchMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.rdna3_hip import (
    Rdna3W4A8MxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.xpu import (
    XPUMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp6 import (
    MxFp6LinearKernel,
    MxFp6LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp6.emulation import (
    EmulationMxfp6LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp6.humming import HummingMxFp6LinearKernel
from vllm.model_executor.kernels.linear.mxfp8 import (
    Mxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp8.aiter import (
    AiterFlyDSLMxfp8LinearKernel,
    AiterTritonMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.b12x import (
    B12xMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.deep_gemm import (
    DeepGemmMxfp8BmmLinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
    FlashInferTrtllmMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.humming import (
    HummingMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.marlin import (
    MarlinMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.pytorch import (
    TorchMxFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    RocmDotScaledMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.xpu import (
    XPUMxFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4 import (
    NvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.nvfp4.b12x import (
    B12xNvFp4LinearKernel,
    B12xNvFp4W4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.cutlass import (
    CutlassNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.fbgemm import (
    FbgemmNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCudnnNvFp4LinearKernel,
    FlashInferCuteDslNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    FlashInferTrtllmNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.humming import (
    HummingHadamardNvFp4LinearKernel,
    HummingNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.marlin import (
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.pytorch import (
    TorchNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.requantization_source import (
    FakeFp8LinearKernel,
    FakeInt8LinearKernel,
    FakeMxFp4LinearKernel,
    FakeMxFp6LinearKernel,
    FakeMxFp8LinearKernel,
    FakeNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
    ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.aiter import (
    AiterFp8BlockScaledMMKernel,
    AiterHipbMMPerTokenFp8ScaledMMLinearKernel,
    AiterInt8ScaledMMLinearKernel,
    AiterPerTokenFp8ScaledMMLinearKernel,
    AiterPreshuffledPerTokenFp8ScaledMMLinearKernel,
    AiterTritonPerTensorFp8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.b12x import (
    B12xFp8BlockScaledMMKernel,
    B12xTensorFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.cpu import (
    CPUFp8BlockScaledMMKernel,
    CPUFp8ChannelWiseScaledMMLinearKernel,
    CPUFp8PerTensorScaledMMLinearKernel,
    CPUFp8W8A8BlockScaledMMKernel,
    CPUFP8W8A8ScaledMMLinearKernel,
    CPUInt8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
    CutlassFp8BlockScaledMMKernel,
    CutlassFP8ScaledMMLinearKernel,
    CutlassInt8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import (
    DeepGemmFp8BlockScaledMMKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import (
    FlashInferFp8DeepGEMMDynamicBlockScaledKernel,
    FlashInferFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.humming import (
    HummingFP8ScaledMMLinearKernel,
    HummingInt8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.marlin import (
    MarlinFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.pytorch import (
    BlockWiseTorchFP8ScaledMMLinearKernel,
    ChannelWiseTorchFP8ScaledMMLinearKernel,
    PerTensorTorchFP8ScaledMMLinearKernel,
    RowWiseTorchFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.rocm import (
    ROCmFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonFp8BlockScaledMMKernel,
    TritonFP8ScaledMMLinearKernel,
    TritonInt8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
    XPUFp8BlockScaledMMKernel,
    XPUFp8W8A16BlockScaledMMKernel,
    XPUW8A8FP8LinearKernel,
    XPUW8A16FP8LinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.zentorch import (
    ZentorchInt8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    prefers_humming,
    prioritize_humming,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    check_activation_quant_fallback,
    kInt8DynamicTokenAsym,
    kInt8DynamicTokenSym,
    kInt8StaticTensorAsym,
    kInt8StaticTensorSym,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
)
from vllm.platforms import PlatformEnum, current_platform

logger = init_logger(__name__)


def _get_linear_backend(*, quantization: str) -> str:
    """Get the linear_backend setting from the current vllm config."""
    from vllm.config import get_current_vllm_config_or_none

    if (config := get_current_vllm_config_or_none()) is None:
        return "auto"
    overrides = config.kernel_config.linear_backend_per_quant
    if overrides is not None and (override := overrides.get(quantization)):
        logger.info_once(
            "Applied linear backend override for %r: %r", quantization, override
        )
        return override
    return config.kernel_config.linear_backend


def _batch_invariant_fp8_kernel(kernel, config, quantization: str):
    can_implement, reason = is_supported_and_can_implement_kernel(kernel, config, None)
    if not can_implement:
        raise ValueError(f"Batch-invariant FP8: {reason}")
    linear_backend = _get_linear_backend(quantization=quantization)
    if linear_backend not in ("auto", "triton"):
        logger.warning_once(
            "VLLM_BATCH_INVARIANT overrides --linear-backend=%s; "
            "using the Triton backend for deterministic execution.",
            linear_backend,
        )
    return kernel


# Kernel classes covered by each --linear-backend value.
_LINEAR_BACKEND_KERNEL_MAP: dict[str, set[type[LinearKernel]]] = {
    "b12x": {
        B12xFp8BlockScaledMMKernel,
        B12xMxFp4LinearKernel,
        B12xMxfp8LinearKernel,
        B12xNvFp4LinearKernel,
        B12xNvFp4W4A16LinearKernel,
        B12xTensorFP8ScaledMMLinearKernel,
    },
    "cutlass": {
        CutlassInt8ScaledMMLinearKernel,
        CutlassFP8ScaledMMLinearKernel,
        CutlassFp8BlockScaledMMKernel,
        CutlassW4A8LinearKernel,
        CutlassNvFp4LinearKernel,
    },
    "flashinfer_cutlass": {
        FlashInferFP8ScaledMMLinearKernel,
        FlashInferFp8DeepGEMMDynamicBlockScaledKernel,
        FlashInferCutlassMxfp8LinearKernel,
        FlashInferCutlassNvFp4LinearKernel,
        FlashInferMxFp4LinearKernel,
    },
    "flashinfer_cutedsl": {
        FlashInferCuteDslNvFp4LinearKernel,
        FlashInferCuteDslNvFp4W4A16LinearKernel,
        FlashInferCutedslMxfp8LinearKernel,
    },
    "flashinfer_trtllm": {
        FlashInferTrtllmMxfp8LinearKernel,
        FlashInferTrtllmNvFp4LinearKernel,
    },
    "flashinfer_cudnn": {
        FlashInferCudnnNvFp4LinearKernel,
    },
    "flashinfer_b12x": {
        FlashInferB12xNvFp4LinearKernel,
    },
    "humming": {
        HummingFP8ScaledMMLinearKernel,
        HummingInt8ScaledMMLinearKernel,
        HummingLinearKernel,
        HummingMxfp8LinearKernel,
        HummingMxFp4LinearKernel,
        HummingMxFp6LinearKernel,
        HummingNvFp4LinearKernel,
    },
    "marlin": {
        MarlinFP8ScaledMMLinearKernel,
        MarlinLinearKernel,
        MarlinMxfp8LinearKernel,
        MarlinNvFp4LinearKernel,
        MarlinMxFp4LinearKernel,
    },
    "triton": {
        TritonInt8ScaledMMLinearKernel,
        TritonFp8BlockScaledMMKernel,
        TritonW4A16LinearKernel,
    },
    "deep_gemm": {
        DeepGemmFp8BlockScaledMMKernel,
        DeepGemmMxfp8BmmLinearKernel,
    },
    "torch": {
        PerTensorTorchFP8ScaledMMLinearKernel,
        ChannelWiseTorchFP8ScaledMMLinearKernel,
        RowWiseTorchFP8ScaledMMLinearKernel,
        BlockWiseTorchFP8ScaledMMLinearKernel,
        TorchMxFp4LinearKernel,
        TorchMxFp8LinearKernel,
        TorchNvFp4LinearKernel,
    },
    "aiter": {
        AiterInt8ScaledMMLinearKernel,
        AiterFp8BlockScaledMMKernel,
        AiterPerTokenFp8ScaledMMLinearKernel,
        AiterPreshuffledPerTokenFp8ScaledMMLinearKernel,
        AiterTritonPerTensorFp8ScaledMMLinearKernel,
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
        AiterMxfp4LinearKernel,
    },
    "machete": {
        MacheteLinearKernel,
    },
    "fbgemm": {
        FbgemmNvFp4LinearKernel,
    },
    "conch": {
        ConchLinearKernel,
    },
    "exllama": {
        ExllamaLinearKernel,
    },
    "emulation": {
        EmulationMxfp8LinearKernel,
        EmulationNvFp4LinearKernel,
        EmulationMxfp6LinearKernel,
        EmulationMxfp4LinearKernel,
    },
    "xpu": {
        XPUW8A8FP8LinearKernel,
        XPUFp8BlockScaledMMKernel,
    },
    "xpu_woq": {
        XPUW8A16FP8LinearKernel,
        XPUFp8W8A16BlockScaledMMKernel,
    },
}


def _filter_kernels_by_backend(
    backend: str,
    kernels: list[type],
) -> list[type]:
    """Prefer matching kernels, falling back to auto by layer type."""
    backend_kernels = _LINEAR_BACKEND_KERNEL_MAP.get(backend, set())
    filtered = [kernel for kernel in kernels if kernel in backend_kernels]
    if not filtered:
        logger.warning_once(
            "--linear-backend=%s has no kernel for this linear layer type; "
            "using automatic selection for that layer type.",
            backend,
        )
        return kernels
    return filtered


def _resolve_backend_kernels(
    kernels: list[type],
    layer_desc: str,
    *,
    quantization: str,
    compute_capability: int | None = None,
) -> list[type]:
    """Apply device priorities and --linear-backend filtering to a kernel list.

    When the requested backend has no kernel for this layer type, fall back
    to the unfiltered list (with a WARNING log) instead of failing engine
    startup: an explicitly requested backend usually provides kernels for a
    single quantization scheme, while a model can contain several linear
    layer types (e.g. NVFP4 MoE projections next to FP8 attention
    projections).
    """
    kernels = prioritize_humming(kernels, compute_capability)
    linear_backend = _get_linear_backend(quantization=quantization)
    if linear_backend == "auto":
        return kernels
    filtered = _filter_kernels_by_backend(linear_backend, kernels)
    if not filtered:
        logger.warning_once(
            "--linear-backend=%s was requested, but no %s kernel exists for "
            "%s layers; falling back to normal kernel selection for this "
            "layer.",
            linear_backend,
            linear_backend,
            layer_desc,
            scope="global",
        )
        return kernels
    return filtered


# in priority/performance order (when available)
_POSSIBLE_INT8_KERNELS: dict[PlatformEnum, list[type[Int8ScaledMMLinearKernel]]] = {
    PlatformEnum.CPU: [ZentorchInt8ScaledMMLinearKernel, CPUInt8ScaledMMLinearKernel],
    PlatformEnum.CUDA: [
        CutlassInt8ScaledMMLinearKernel,
        TritonInt8ScaledMMLinearKernel,
        HummingInt8ScaledMMLinearKernel,
    ],
    PlatformEnum.ROCM: [AiterInt8ScaledMMLinearKernel, TritonInt8ScaledMMLinearKernel],
    PlatformEnum.XPU: [TritonInt8ScaledMMLinearKernel],
}

# in priority/performance order (when available)
_POSSIBLE_FP8_KERNELS: dict[PlatformEnum, list[type[FP8ScaledMMLinearKernel]]] = {
    PlatformEnum.CUDA: [
        FlashInferFP8ScaledMMLinearKernel,
        CutlassFP8ScaledMMLinearKernel,
        B12xTensorFP8ScaledMMLinearKernel,
        PerTensorTorchFP8ScaledMMLinearKernel,
        ChannelWiseTorchFP8ScaledMMLinearKernel,
        MarlinFP8ScaledMMLinearKernel,
        HummingFP8ScaledMMLinearKernel,
    ],
    PlatformEnum.ROCM: [
        AiterHipbMMPerTokenFp8ScaledMMLinearKernel,
        AiterPreshuffledPerTokenFp8ScaledMMLinearKernel,
        AiterPerTokenFp8ScaledMMLinearKernel,
        AiterTritonPerTensorFp8ScaledMMLinearKernel,
        ROCmFP8ScaledMMLinearKernel,
        PerTensorTorchFP8ScaledMMLinearKernel,
        RowWiseTorchFP8ScaledMMLinearKernel,
        ChannelWiseTorchFP8ScaledMMLinearKernel,
    ],
    PlatformEnum.CPU: [
        CPUFP8W8A8ScaledMMLinearKernel,
        CPUFp8PerTensorScaledMMLinearKernel,
        CPUFp8ChannelWiseScaledMMLinearKernel,
        PerTensorTorchFP8ScaledMMLinearKernel,
        ChannelWiseTorchFP8ScaledMMLinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUW8A16FP8LinearKernel,
        XPUW8A8FP8LinearKernel,
        PerTensorTorchFP8ScaledMMLinearKernel,
        ChannelWiseTorchFP8ScaledMMLinearKernel,
    ],
}


# in priority/performance order (when available)
_POSSIBLE_FP8_BLOCK_KERNELS: dict[
    PlatformEnum, list[type[Fp8BlockScaledMMLinearKernel | FP8ScaledMMLinearKernel]]
] = {
    PlatformEnum.CUDA: [
        FlashInferFp8DeepGEMMDynamicBlockScaledKernel,
        DeepGemmFp8BlockScaledMMKernel,
        CutlassFp8BlockScaledMMKernel,
        B12xFp8BlockScaledMMKernel,
        MarlinFP8ScaledMMLinearKernel,
        HummingFP8ScaledMMLinearKernel,
        TritonFp8BlockScaledMMKernel,
        BlockWiseTorchFP8ScaledMMLinearKernel,
    ],
    PlatformEnum.ROCM: [
        AiterFp8BlockScaledMMKernel,
        TritonFp8BlockScaledMMKernel,
    ],
    PlatformEnum.CPU: [
        CPUFp8W8A8BlockScaledMMKernel,  # W8A8 preferred; falls back to W8A16 below
        CPUFp8BlockScaledMMKernel,
    ],
    PlatformEnum.XPU: [
        XPUFp8W8A16BlockScaledMMKernel,
        XPUFp8BlockScaledMMKernel,
        TritonFp8BlockScaledMMKernel,
        BlockWiseTorchFP8ScaledMMLinearKernel,
    ],
}

_POSSIBLE_WFP8A16_KERNELS: dict[PlatformEnum, list[type[FP8ScaledMMLinearKernel]]] = {
    PlatformEnum.CUDA: [
        HummingFP8ScaledMMLinearKernel,
        MarlinFP8ScaledMMLinearKernel,
    ],
    PlatformEnum.ROCM: [
        # To be added
    ],
    PlatformEnum.CPU: [
        # To be added
    ],
    PlatformEnum.XPU: [
        XPUW8A16FP8LinearKernel,
    ],
}

# in priority/performance order (when available)
_POSSIBLE_KERNELS: dict[PlatformEnum, list[type[MPLinearKernel]]] = {
    PlatformEnum.CUDA: [
        CutlassW4A8LinearKernel,
        MacheteLinearKernel,
        MarlinLinearKernel,
        ConchLinearKernel,
        ExllamaLinearKernel,
        TritonW4A16LinearKernel,
        HummingLinearKernel,
    ],
    PlatformEnum.ROCM: [
        RDNA3W4A16LinearKernel,
        RDNAHybridW4A16LinearKernel,
        RDNAW8A16LinearKernel,
        TritonW4A16LinearKernel,
        ConchLinearKernel,
        ExllamaLinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUW4A8IntLinearKernel,
        XPUwNa16LinearKernel,
    ],
    PlatformEnum.CPU: [
        Dynamic4bitLinearKernel,
        ZentorchWNA16LinearKernel,
        CPUWNA16LinearKernel,
    ],
}

# in priority/performance order (when available)
_POSSIBLE_MXFP8_KERNELS: dict[PlatformEnum, list[type[Mxfp8LinearKernel]]] = {
    PlatformEnum.CUDA: [
        FlashInferCutedslMxfp8LinearKernel,
        FlashInferCutlassMxfp8LinearKernel,
        MarlinMxfp8LinearKernel,
        B12xMxfp8LinearKernel,
        EmulationMxfp8LinearKernel,
        HummingMxfp8LinearKernel,
        FlashInferTrtllmMxfp8LinearKernel,
        TorchMxFp8LinearKernel,
    ],
    PlatformEnum.ROCM: [
        # AITER FlyDSL, then AITER Triton: each claims only its tuned (N, K).
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
        # Native CDNA4 (gfx950) MX linear; is_supported() gates to gfx95x and
        # falls through to BF16 emulation (hipBLASLt) elsewhere / on regression.
        RocmDotScaledMxfp8LinearKernel,
        EmulationMxfp8LinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUMxFp8LinearKernel,
        TorchMxFp8LinearKernel,
        EmulationMxfp8LinearKernel,
    ],
}

_POSSIBLE_NVFP4_KERNELS: dict[PlatformEnum, list[type[NvFp4LinearKernel]]] = {
    PlatformEnum.CUDA: [
        FlashInferCuteDslNvFp4LinearKernel,
        FlashInferCutlassNvFp4LinearKernel,
        FlashInferB12xNvFp4LinearKernel,
        CutlassNvFp4LinearKernel,
        # Weight-only: a fallback on a W4A4-capable checkpoint, not a preference.
        FlashInferCuteDslNvFp4W4A16LinearKernel,
        MarlinNvFp4LinearKernel,
        FlashInferTrtllmNvFp4LinearKernel,
        FlashInferCudnnNvFp4LinearKernel,
        FbgemmNvFp4LinearKernel,
        B12xNvFp4LinearKernel,
        B12xNvFp4W4A16LinearKernel,
        TorchNvFp4LinearKernel,
        EmulationNvFp4LinearKernel,
        HummingNvFp4LinearKernel,
    ],
    PlatformEnum.ROCM: [
        EmulationNvFp4LinearKernel,
    ],
}

_POSSIBLE_MXFP6_KERNELS: dict[PlatformEnum, list[type[MxFp6LinearKernel]]] = {
    PlatformEnum.CUDA: [
        HummingMxFp6LinearKernel,
        EmulationMxfp6LinearKernel,
    ],
    PlatformEnum.ROCM: [
        EmulationMxfp6LinearKernel,
    ],
}

_POSSIBLE_MXFP4_KERNELS: dict[PlatformEnum, list[type[MxFp4LinearKernel]]] = {
    PlatformEnum.CUDA: [
        FlashInferMxFp4LinearKernel,
        MarlinMxFp4LinearKernel,
        HummingMxFp4LinearKernel,
        B12xMxFp4LinearKernel,
        EmulationMxfp4LinearKernel,
    ],
    PlatformEnum.ROCM: [
        Rdna3W4A8MxFp4LinearKernel,
        AiterMxfp4LinearKernel,
        EmulationMxfp4LinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUMxFp4LinearKernel,
        TorchMxFp4LinearKernel,
    ],
}

_KernelT = TypeVar("_KernelT", bound=ScaledMMLinearKernel | MMLinearKernel)
_LinearKernelT = TypeVar("_LinearKernelT", bound=LinearKernel)
_KernelConfigT = TypeVar("_KernelConfigT", bound=MMLinearLayerConfig)


def _check_activation_fallback(
    kernel: type[LinearKernel], activation_quant_key: QuantKey | None
) -> str | None:
    return check_activation_quant_fallback(
        kernel.__name__,
        activation_quant_key,
        kernel.executed_activation_key(activation_quant_key),
    )


def _quant_scheme_check(
    weight_key: QuantKey, activation_key: QuantKey | None
) -> Callable[[type[MxFp4LinearKernel | Mxfp8LinearKernel]], str | None]:
    def check(kernel_cls: type[MxFp4LinearKernel | Mxfp8LinearKernel]) -> str | None:
        if kernel_cls._supports_quant_scheme(weight_key, activation_key):
            return None
        return f"quantization scheme {weight_key}x{activation_key} not supported"

    return check


def _first_usable_kernel(
    kernels: list[type[_LinearKernelT]],
    config: Any,
    activation_quant_key: QuantKey | None,
    extra_check: Callable[[type[_LinearKernelT]], str | None] | None = None,
    phase: PhaseSpec | None = None,
) -> tuple[type[_LinearKernelT] | None, list[str]]:
    """The first kernel in priority order that is enabled, supported, serves
    `phase`, implements `config` and may run `activation_quant_key`, plus why
    earlier ones were skipped."""
    failure_reasons = []
    for kernel_cls in kernels:
        if kernel_cls.__name__ in envs.VLLM_DISABLED_KERNELS:
            failure_reasons.append(
                f" {kernel_cls.__name__} disabled by environment variable"
            )
            continue

        is_supported, reason = kernel_cls.is_supported()
        if not is_supported:
            failure_reasons.append(f"{kernel_cls.__name__}: {reason}")
            continue

        if extra_check is not None and (reason := extra_check(kernel_cls)):
            failure_reasons.append(f"{kernel_cls.__name__}: {reason}")
            continue

        if (
            phase is not None
            and phase.prefill not in kernel_cls.phase_activation_keys()
        ):
            failure_reasons.append(
                f"{kernel_cls.__name__}: cannot serve "
                f"quantization_config.linear.phase ({phase})"
            )
            continue

        can_implement, reason = kernel_cls.can_implement(config)
        if not can_implement:
            failure_reasons.append(f"{kernel_cls.__name__}: {reason}")
            continue

        if reason := _check_activation_fallback(kernel_cls, activation_quant_key):
            failure_reasons.append(reason)
            continue

        return kernel_cls, failure_reasons
    return None, failure_reasons


def _int8_activation_quant_key(config: Int8ScaledMMLinearLayerConfig) -> QuantKey:
    if config.is_static_input_scheme:
        return kInt8StaticTensorSym if config.input_symmetric else kInt8StaticTensorAsym
    return kInt8DynamicTokenSym if config.input_symmetric else kInt8DynamicTokenAsym


def is_supported_and_can_implement_kernel(
    kernel: type[_KernelT], config: _KernelConfigT, compute_capability: int | None
) -> tuple[bool, str]:
    if kernel.__name__ in envs.VLLM_DISABLED_KERNELS:
        return False, f" {kernel.__name__} is disabled by environment variable"

    if compute_capability is None:
        _cc = current_platform.get_device_capability()
        if _cc is not None:
            compute_capability = _cc[0] * 10 + _cc[1]

    is_supported, failure_reason = kernel.is_supported(compute_capability)
    if not is_supported:
        return False, f"{kernel.__name__} {failure_reason}."

    can_implement, failure_reason = kernel.can_implement(config)
    if not can_implement:
        return (
            False,
            f"{kernel.__name__} {failure_reason}.",
        )

    return True, ""


def choose_scaled_mm_linear_kernel(
    config: _KernelConfigT,
    possible_kernels: dict[PlatformEnum, list[type[_KernelT]]],
    compute_capability: int | None = None,
    force_kernel: type[_KernelT] | None = None,
    *,
    quantization: str,
    activation_quant_key: QuantKey | None = None,
) -> type[_KernelT]:
    """Choose a _KernelT that can implement the given config for the
    given compute capability. Attempts to choose the best kernel in terms of
    performance.

    Args:
        config (_KernelConfigT): Description of the linear layer
            to be implemented.
        possible_kernels (dict[PlatformEnum, list[_KernelT]]): A
            dictionary of platforms and their list of possible kernels.
        compute_capability (Optional[int], optional): The compute capability of
            the target device, if None uses `current_platform` to get the
            compute capability. Defaults to None.
        force_kernel (Optional[type[_KernelT]]): An Optional forced kernel to override
            the possible_kernels if it can be implemented. If None, it will only try the
            possible kernels.
        quantization: Quantization scheme used to select a backend override.
        activation_quant_key: Activation quantization the layer requests.

    Raises:
        ValueError: If no kernel can implement the given config.

    Returns:
        _KernelT: Chosen kernel.

    """
    failure_reason_list = []

    if force_kernel is not None:
        can_implement, failure_reason = is_supported_and_can_implement_kernel(
            force_kernel, config, compute_capability
        )
        if can_implement:
            failure_reason = (
                _check_activation_fallback(force_kernel, activation_quant_key) or ""
            )
            if not failure_reason:
                return force_kernel

        logger.info_once(
            "Tried to force %s, but the kernel couldn't be implemented: %s",
            force_kernel.__name__,
            failure_reason,
            scope="global",
        )

    platform_kernels = possible_kernels.get(current_platform._enum, [])

    # Apply --linear-backend filtering when set.
    platform_kernels = _resolve_backend_kernels(
        platform_kernels,
        "scaled-mm",
        quantization=quantization,
        compute_capability=compute_capability,
    )

    for kernel in platform_kernels:
        is_supported_and_can_implement, failure_reason = (
            is_supported_and_can_implement_kernel(kernel, config, compute_capability)
        )
        if is_supported_and_can_implement:
            fallback_reason = _check_activation_fallback(kernel, activation_quant_key)
            if fallback_reason is None:
                return kernel
            failure_reason = fallback_reason
        failure_reason_list.append(failure_reason)

    raise ValueError(
        "Failed to find a kernel that can implement the "
        "ScaledMM linear layer. Reasons: \n" + "\n".join(failure_reason_list)
    )


def init_fp8_linear_kernel(
    activation_quant_key: QuantKey,
    weight_quant_key: QuantKey,
    input_dtype: torch.dtype,
    out_dtype: torch.dtype,
    weight_shape: tuple[int, int],
    force_kernel: type[FP8ScaledMMLinearKernel] | None = None,
    module_name: str | None = None,
) -> FP8ScaledMMLinearKernel | Fp8BlockScaledMMLinearKernel:
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeFp8LinearKernel()

    scaled_mm_linear_kernel_config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=weight_quant_key,
        activation_quant_key=activation_quant_key,
        input_dtype=input_dtype,
        out_dtype=out_dtype,
        weight_shape=weight_shape,
    )

    if activation_quant_key.scale.group_shape.is_per_group():
        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_rocm() or current_platform.is_xpu()
        ):
            force_kernel = _batch_invariant_fp8_kernel(
                TritonFp8BlockScaledMMKernel,
                scaled_mm_linear_kernel_config,
                "fp8_block_w8a8",
            )

        kernel_type = choose_scaled_mm_linear_kernel(
            config=scaled_mm_linear_kernel_config,
            possible_kernels=_POSSIBLE_FP8_BLOCK_KERNELS,  # type: ignore[misc]
            quantization="fp8_block_w8a8",
            force_kernel=force_kernel,
            activation_quant_key=activation_quant_key,
        )
        if module_name:
            logger.debug_once(
                "Selected %s for %s",
                kernel_type.__name__,
                module_name,
                scope="global",
            )

        # TODO make scaled_mm kernels inherit from MMLinearKernel
        # only MarlinFP8ScaledMMLinearKernel is a type of FP8ScaledMMLinearKernel.
        if issubclass(kernel_type, FP8ScaledMMLinearKernel):
            return kernel_type(
                scaled_mm_linear_kernel_config,
                layer_param_names=[
                    "weight",
                    "weight_scale",
                    "input_scale",
                    "input_scale_ub",
                ],
            )

        return kernel_type(
            scaled_mm_linear_kernel_config,
        )

    else:
        if envs.VLLM_BATCH_INVARIANT and current_platform.is_rocm():
            force_kernel = _batch_invariant_fp8_kernel(
                TritonFP8ScaledMMLinearKernel,
                scaled_mm_linear_kernel_config,
                "fp8_w8a8",
            )

        kernel_type = choose_scaled_mm_linear_kernel(
            config=scaled_mm_linear_kernel_config,
            possible_kernels=_POSSIBLE_FP8_KERNELS,  # type: ignore[arg-type]
            quantization="fp8_w8a8",
            force_kernel=force_kernel,
            activation_quant_key=activation_quant_key,
        )
        if module_name:
            logger.debug_once(
                "Selected %s for %s",
                kernel_type.__name__,
                module_name,
                scope="global",
            )

        return kernel_type(
            scaled_mm_linear_kernel_config,
            layer_param_names=[
                "weight",
                "weight_scale",
                "input_scale",
                "input_scale_ub",
            ],
        )


def fp8_scaled_mm_is_batch_invariant(
    kernel: FP8ScaledMMLinearKernel | Fp8BlockScaledMMLinearKernel,
) -> bool:
    """Whether a row's output from the kernel is independent of the other rows."""
    # Weight-only here, and Humming honors VLLM_BATCH_INVARIANT itself.
    if isinstance(kernel, HummingFP8ScaledMMLinearKernel):
        return True
    if not isinstance(
        kernel, (CutlassFP8ScaledMMLinearKernel, TritonFP8ScaledMMLinearKernel)
    ):
        return False
    # A dynamic per-tensor activation scale is an amax over every row.
    scale = kernel.config.activation_quant_key.scale
    return scale.static or not scale.group_shape.is_per_tensor()


def init_int8_linear_kernel(
    is_channelwise: bool,
    is_static_input_scheme: bool,
    input_symmetric: bool,
    module_name: str,
    is_fused_module: bool = False,
) -> Int8ScaledMMLinearKernel:
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeInt8LinearKernel()

    config = Int8ScaledMMLinearLayerConfig(
        is_channelwise=is_channelwise,
        is_static_input_scheme=is_static_input_scheme,
        input_symmetric=input_symmetric,
        is_fused_module=is_fused_module,
    )

    kernel_type = choose_scaled_mm_linear_kernel(
        config,
        _POSSIBLE_INT8_KERNELS,
        quantization="int8_w8a8",
        activation_quant_key=_int8_activation_quant_key(config),
    )

    logger.debug_once(
        "Selected %s for %s",
        kernel_type.__name__,
        module_name,
        scope="global",
    )

    return kernel_type(
        config,
        layer_param_names=[
            "weight",
            "weight_scale",
            "input_scale",
            "input_zero_point",
            "azp_adj",
        ],
    )


def choose_mp_linear_kernel(
    config: MPLinearLayerConfig, compute_capability: int | None = None
) -> type[MPLinearKernel]:
    """Choose an MPLinearKernel that can implement the given config for the given
     compute capability. Attempts to choose the best kernel in terms of
     performance.

    Args:
        config (MPLinearLayerConfig): Description of the linear layer to be
            implemented.
        compute_capability (Optional[int], optional): The compute capability of
            the target device, if None uses `current_platform` to get
            the compute capability. Defaults to None.

    Raises:
        ValueError: If no kernel can implement the given config.

    Returns:
        type[MPLinearKernel]: Chosen kernel.

    """
    # NOTE: not skipped for requantization sources (unlike the `init_*` selectors):
    # this returns a kernel class that callers use (`__name__`) and instantiate, so
    # a placeholder would be required, while no scheme using it implements
    # `dequantize_weight` and can be a requantization source yet.
    if compute_capability is None:
        if current_platform is None:
            raise ValueError("Cannot determine compute capability")
        _cc = current_platform.get_device_capability()
        if _cc is not None:
            compute_capability = _cc[0] * 10 + _cc[1]

    platform_kernels = _POSSIBLE_KERNELS.get(current_platform._enum, [])

    # Apply --linear-backend filtering when set.
    platform_kernels = _resolve_backend_kernels(
        platform_kernels,
        "mixed-precision",
        quantization="mixed_precision",
        compute_capability=compute_capability,
    )

    prefer_batch_invariant = envs.VLLM_BATCH_INVARIANT and current_platform.is_cuda()
    if prefer_batch_invariant:
        platform_kernels = sorted(
            platform_kernels, key=lambda k: not k.supports_batch_invariance()
        )

    failure_reasons = []
    for kernel in platform_kernels:
        if kernel.__name__ in envs.VLLM_DISABLED_KERNELS:
            failure_reasons.append(
                f" {kernel.__name__} disabled by environment variable"
            )
            continue
        is_supported, failure_reason = kernel.is_supported(compute_capability)
        if not is_supported:
            failure_reasons.append(f"{kernel.__name__} {failure_reason}")
            continue

        can_implement, failure_reason = kernel.can_implement(config)
        if can_implement:
            logger.debug_once("Using %s for mixed-precision linear", kernel.__name__)
            return kernel
        else:
            failure_reasons.append(
                f" {kernel.__name__} cannot implement due to: {failure_reason}"
            )

    raise ValueError(
        "Failed to find a kernel that can implement the "
        "WNA16 linear layer. Reasons: \n" + "\n".join(failure_reasons)
    )


def init_mxfp8_linear_kernel(
    *,
    weight_shape: tuple[int, int],
    bmm_batch_size: int | None = None,
    activation_quant_key: QuantKey | None = kMxfp8Dynamic,
) -> Mxfp8LinearKernel:
    """Select and instantiate the best MXFP8 linear kernel for the
    current platform and `(N, K)` weight shape.

    Omitted activation keys preserve the existing W8A8 selection and A16
    fallback. Explicit None requests weight-only execution.
    Returns a placeholder for requantization sources, which have no kernel.
    """
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeMxFp8LinearKernel()

    activation_quant_key = _resolve_linear_activation_key(activation_quant_key)
    config = Mxfp8LinearLayerConfig(
        weight_shape=weight_shape,
        bmm_batch_size=bmm_batch_size,
        activation_quant_key=activation_quant_key,
    )

    platform = current_platform._enum
    possible: list[type[Mxfp8LinearKernel]]
    if bmm_batch_size is not None:
        possible = (
            [DeepGemmMxfp8BmmLinearKernel, EmulationMxfp8LinearKernel]
            if current_platform.is_cuda()
            else []
        )
    else:
        possible = list(_POSSIBLE_MXFP8_KERNELS.get(platform, []))

    if (
        envs.VLLM_BATCH_INVARIANT
        and platform is PlatformEnum.CUDA
        and bmm_batch_size is None
    ):
        possible = prioritize_humming(possible)
        possible = [k for k in possible if k.supports_batch_invariance()]

    # Apply --linear-backend filtering when set.
    possible = _resolve_backend_kernels(
        possible,
        "MXFP8",
        quantization="mxfp8",
    )

    kernel_cls, failure_reasons = _first_usable_kernel(
        possible,
        config,
        activation_quant_key,
        _quant_scheme_check(kMxfp8Static, activation_quant_key),
    )
    if kernel_cls is not None:
        logger.debug_once("Using %s for MXFP8 GEMM", kernel_cls.__name__)
        return kernel_cls(config)

    raise ValueError(
        "Failed to find a kernel that can implement the "
        "MXFP8 linear layer. Reasons: \n" + "\n".join(failure_reasons)
    )


def _user_linear_activation_override() -> QuantKey | None:
    """User's linear activation override from quantization_config, or None."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.config.quantization import user_activation_override

    return user_activation_override("linear", get_current_vllm_config_or_none())[0]


def _user_linear_activation_override_is_set() -> bool:
    """Whether the user set the linear activation, explicit `null` included."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.config.quantization import user_activation_override

    return user_activation_override("linear", get_current_vllm_config_or_none())[1]


def _user_linear_phase(use_a16: bool) -> PhaseSpec | None:
    """`quantization_config.linear.phase` if it is set and the NVFP4 linear is
    W4A16."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    model_config = config.model_config if config else None
    args = model_config.quantization_config if model_config else None
    if not isinstance(args, QuantizationConfigArgs) or args.linear is None:
        return None
    phase = args.linear.phase
    if phase is None:
        return None
    assert model_config is not None
    if not use_a16:
        logger.warning_once(
            "quantization_config.linear.phase (%s) applies only to NVFP4 W4A16 "
            "linears; NVFP4 W4A4 linears keep their activations.",
            str(phase),
        )
        return None
    if model_config.dtype != torch.bfloat16:
        raise ValueError(
            "quantization_config.linear.phase needs BF16 activations (--dtype bfloat16)"
        )
    if envs.VLLM_BATCH_INVARIANT:
        raise ValueError(
            "quantization_config.linear.phase makes outputs depend on the rows "
            "in a step and is not supported with VLLM_BATCH_INVARIANT"
        )
    logger.info_once(
        "Applying quantization_config.linear.phase (%s) to NVFP4 W4A16 linears.",
        str(phase),
    )
    return phase


def _resolve_linear_activation_key(
    model_activation_key: QuantKey | None,
) -> QuantKey | None:
    """Apply `--quantization-config.linear.activation` to the checkpoint's
    activation key. The override wins: it may replace a checkpoint's MXFP4
    activations with a format a kernel computes directly (e.g. int8), or with
    `null` to run the layer weight-only."""
    user_override = _user_linear_activation_override()
    if (
        user_override is None and not _user_linear_activation_override_is_set()
    ) or user_override == model_activation_key:
        return model_activation_key
    if model_activation_key is not None:
        logger.warning_once(
            "Checkpoint declares linear activation=%s; using "
            "quantization_config.linear.activation=%s instead.",
            model_activation_key,
            user_override,
        )
    return user_override


def init_mxfp4_linear_kernel(
    activation_quant_key: QuantKey | None = None,
) -> MxFp4LinearKernel:
    """Select and instantiate the best MXFP4 linear kernel for the
    current platform.

    Returns a placeholder for requantization sources, which have no kernel."""
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeMxFp4LinearKernel()

    activation_quant_key = _resolve_linear_activation_key(activation_quant_key)
    config = MxFp4LinearLayerConfig(
        activation_quant_key=activation_quant_key,
    )

    platform = current_platform._enum
    possible = list(_POSSIBLE_MXFP4_KERNELS.get(platform, []))

    if envs.VLLM_BATCH_INVARIANT and platform in (
        PlatformEnum.CUDA,
        PlatformEnum.ROCM,
    ):
        possible = [k for k in possible if k.supports_batch_invariance()]

    # Apply --linear-backend filtering when set.
    possible = _resolve_backend_kernels(
        possible,
        "MXFP4",
        quantization="mxfp4",
    )

    kernel_cls, failure_reasons = _first_usable_kernel(
        possible,
        config,
        activation_quant_key,
        _quant_scheme_check(kMxfp4Static, activation_quant_key),
    )
    if kernel_cls is not None:
        logger.debug_once("Using %s for MXFP4 GEMM", kernel_cls.__name__)
        return kernel_cls(config)

    raise ValueError(
        "Failed to find a kernel that can implement the "
        "MXFP4 linear layer. Reasons: \n" + "\n".join(failure_reasons)
    )


def init_mxfp6_linear_kernel(
    weight_quant_key: QuantKey,
    activation_quant_key: QuantKey | None = None,
) -> MxFp6LinearKernel:
    """Select and instantiate the best MXFP6 linear kernel for the
    current platform.

    Returns a placeholder for requantization sources, which have no kernel."""
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeMxFp6LinearKernel()

    config = MxFp6LinearLayerConfig(
        weight_quant_key=weight_quant_key,
        activation_quant_key=activation_quant_key,
    )

    linear_backend = _get_linear_backend(quantization="mxfp6")

    platform = current_platform._enum
    possible = list(_POSSIBLE_MXFP6_KERNELS.get(platform, []))

    # Apply --linear-backend filtering when set.
    if linear_backend != "auto":
        filtered = _filter_kernels_by_backend(linear_backend, possible)
        if not filtered:
            raise ValueError(
                f"--linear-backend={linear_backend} was requested but no "
                f"'{linear_backend}' kernel exists for MXFP6 layers."
            )
        possible = filtered

    kernel_cls, failure_reasons = _first_usable_kernel(
        possible, config, activation_quant_key
    )
    if kernel_cls is not None:
        logger.debug_once("Using %s for MXFP6 GEMM", kernel_cls.__name__)
        return kernel_cls(config)

    raise ValueError(
        "Failed to find a kernel that can implement the "
        "MXFP6 linear layer. Reasons: \n" + "\n".join(failure_reasons)
    )


def init_wfp8_a16_linear_kernel(
    weight_quant_key: QuantKey,
    activation_quant_key: QuantKey,
    weight_shape: tuple[int, int],
    input_dtype: torch.dtype,
    out_dtype: torch.dtype,
    force_kernel: type[FP8ScaledMMLinearKernel] | None = None,
    module_name: str | None = None,
) -> FP8ScaledMMLinearKernel:
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeFp8LinearKernel()

    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=weight_quant_key,
        activation_quant_key=activation_quant_key,
        weight_shape=weight_shape,
        input_dtype=input_dtype,
        out_dtype=out_dtype,
    )

    kernel_type = choose_scaled_mm_linear_kernel(
        config,
        _POSSIBLE_WFP8A16_KERNELS,
        quantization="w8a16_fp8",
        force_kernel=force_kernel,
    )

    if module_name:
        logger.debug_once(
            "Selected %s for %s",
            kernel_type.__name__,
            module_name,
            scope="global",
        )

    return kernel_type(
        config,
        layer_param_names=["weight", "weight_scale", "input_scale", "input_scale_ub"],
    )


def init_nvfp4_linear_kernel(
    use_a16: bool = False, act_dtype: torch.dtype | None = None
) -> NvFp4LinearKernel:
    """Select and instantiate the best NVFP4 linear kernel for the
    current platform.

    Args:
        use_a16: Weight-only (W4A16) instead of W4A4.
        act_dtype: Activation dtype of a W4A16 layer, so that BF16-only
            kernels are skipped for FP16 models. None if unknown.

    Returns:
        The kernel, or a placeholder for requantization sources, which have
        no kernel.

    """
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeNvFp4LinearKernel()

    phase = _user_linear_phase(use_a16)
    config = NvFp4LinearLayerConfig(act_dtype=act_dtype, phase=phase)
    a16_kernels = (
        B12xNvFp4W4A16LinearKernel,
        FlashInferCuteDslNvFp4W4A16LinearKernel,
        MarlinNvFp4LinearKernel,
        HummingNvFp4LinearKernel,
    )

    # VLLM_BATCH_INVARIANT forces deterministic execution: Humming for W4A16,
    # otherwise CUTLASS, or emulation where CUTLASS is unsupported. It
    # overrides --linear-backend.
    force_kernel: type[NvFp4LinearKernel] | None = None
    quantization = "nvfp4_w4a16" if use_a16 else "nvfp4_w4a4"
    linear_backend = _get_linear_backend(quantization=quantization)
    if envs.VLLM_BATCH_INVARIANT:
        if use_a16:
            force_kernel, bi_backend = HummingNvFp4LinearKernel, "humming"
        else:
            cutlass_supported, reason = CutlassNvFp4LinearKernel.is_supported()
            if cutlass_supported:
                force_kernel, bi_backend = CutlassNvFp4LinearKernel, "cutlass"
            else:
                logger.info_once(
                    "VLLM_BATCH_INVARIANT is set but the batch-invariant NVFP4 "
                    "kernel is not supported on this platform; falling back to "
                    "emulation for deterministic execution. Reason: %s",
                    reason,
                )
                force_kernel, bi_backend = EmulationNvFp4LinearKernel, "emulation"
        if linear_backend not in ("auto", bi_backend):
            logger.warning_once(
                "VLLM_BATCH_INVARIANT overrides --linear-backend=%s; using the "
                "%s backend for deterministic execution.",
                linear_backend,
                bi_backend,
            )
    elif linear_backend == "auto" and use_a16 and phase is None:
        _cc = current_platform.get_device_capability()
        compute_capability = _cc.to_int() if _cc is not None else None
        # Weight-only: prefer FlashInfer CuTe-DSL W4A16 on SM100/103,
        # Humming then Marlin where Humming is preferred, and Marlin elsewhere.
        cutedsl_ok, _ = FlashInferCuteDslNvFp4W4A16LinearKernel.is_supported(
            compute_capability
        )
        cutedsl_ok = (
            cutedsl_ok
            and FlashInferCuteDslNvFp4W4A16LinearKernel.can_implement(config)[0]
        )
        if compute_capability in (100, 103) and cutedsl_ok:
            force_kernel = FlashInferCuteDslNvFp4W4A16LinearKernel
        elif not prefers_humming(compute_capability):
            force_kernel = MarlinNvFp4LinearKernel

    if force_kernel is not None:
        if use_a16 and force_kernel not in a16_kernels:
            raise ValueError(f"{force_kernel.__name__} does not support W4A16")
        is_supported, reason = force_kernel.is_supported()
        if is_supported:
            is_supported, reason = force_kernel.can_implement(config)
        if not is_supported:
            raise ValueError(
                f"Forced NVFP4 kernel {force_kernel.__name__} is not "
                f"supported: {reason}"
            )
        logger.debug_once("Using %s for NVFP4 GEMM", force_kernel.__name__)
        return force_kernel(config)

    # Auto-select from registry (or --linear-backend filtered).
    platform = current_platform._enum
    possible = list(_POSSIBLE_NVFP4_KERNELS.get(platform, []))
    if use_a16:
        possible = [kernel for kernel in possible if kernel in a16_kernels]

    # Apply --linear-backend filtering when set.
    possible = _resolve_backend_kernels(
        possible,
        "NVFP4",
        quantization=quantization,
    )

    kernel_cls, failure_reasons = _first_usable_kernel(
        possible, config, None if use_a16 else kNvfp4Dynamic, phase=phase
    )
    if kernel_cls is not None:
        if kernel_cls is EmulationNvFp4LinearKernel and failure_reasons:
            logger.warning_once(
                "NVFP4 linear falling back to the slow and unoptimized "
                "emulation backend as no optimized backend is available "
                "(unavailable reasons:\n - %s\n). "
                "In case you expect one of these backends to be used, "
                "please verify your environment.",
                "\n - ".join(failure_reasons),
            )

        logger.debug_once("Using %s for NVFP4 GEMM", kernel_cls.__name__)
        return kernel_cls(config)

    raise ValueError(
        "Failed to find a kernel that can implement the "
        "NVFP4 linear layer. Reasons: \n" + "\n".join(failure_reasons)
    )


def register_linear_kernel(
    kernel_class: type,
    platform: PlatformEnum,
    kernel_type: str = "mp",
) -> None:
    """Register a new linear kernel class to be considered in kernel selection.

    Args:
        kernel_class (type): The kernel class to register.
        platform (PlatformEnum): The platform for which this kernel is applicable.
        kernel_type (str): The type of the kernel, either "mp", "int8", "fp8",
            "fp8_block", "mxfp8", "nvfp4", "mxfp4" or "mxfp6". Defaults to "mp".

    Raises:
        ValueError: If the kernel_type is not recognized.

    """
    if kernel_type == "mp":
        if platform not in _POSSIBLE_KERNELS:
            _POSSIBLE_KERNELS[platform] = []
        _POSSIBLE_KERNELS[platform].append(kernel_class)
    elif kernel_type == "int8":
        if platform not in _POSSIBLE_INT8_KERNELS:
            _POSSIBLE_INT8_KERNELS[platform] = []
        _POSSIBLE_INT8_KERNELS[platform].append(kernel_class)
    elif kernel_type == "fp8":
        if platform not in _POSSIBLE_FP8_KERNELS:
            _POSSIBLE_FP8_KERNELS[platform] = []
        _POSSIBLE_FP8_KERNELS[platform].append(kernel_class)
    elif kernel_type == "fp8_block":
        if platform not in _POSSIBLE_FP8_BLOCK_KERNELS:
            _POSSIBLE_FP8_BLOCK_KERNELS[platform] = []
        _POSSIBLE_FP8_BLOCK_KERNELS[platform].append(kernel_class)
    elif kernel_type == "mxfp8":
        if platform not in _POSSIBLE_MXFP8_KERNELS:
            _POSSIBLE_MXFP8_KERNELS[platform] = []
        _POSSIBLE_MXFP8_KERNELS[platform].append(kernel_class)
    elif kernel_type == "nvfp4":
        if platform not in _POSSIBLE_NVFP4_KERNELS:
            _POSSIBLE_NVFP4_KERNELS[platform] = []
        _POSSIBLE_NVFP4_KERNELS[platform].append(kernel_class)
    elif kernel_type == "mxfp4":
        if platform not in _POSSIBLE_MXFP4_KERNELS:
            _POSSIBLE_MXFP4_KERNELS[platform] = []
        _POSSIBLE_MXFP4_KERNELS[platform].append(kernel_class)
    elif kernel_type == "mxfp6":
        if platform not in _POSSIBLE_MXFP6_KERNELS:
            _POSSIBLE_MXFP6_KERNELS[platform] = []
        _POSSIBLE_MXFP6_KERNELS[platform].append(kernel_class)
    else:
        raise ValueError(f"Unrecognized kernel type: {kernel_type}")


__all__ = [
    "LinearKernel",
    "HummingHadamardNvFp4LinearKernel",
    "fp8_scaled_mm_is_batch_invariant",
    "init_fp8_linear_kernel",
    "init_int8_linear_kernel",
    "init_nvfp4_linear_kernel",
    "choose_mp_linear_kernel",
    "register_linear_kernel",
    "init_wfp8_a16_linear_kernel",
    "FP8ScaledMMLinearKernel",
    "Int8ScaledMMLinearKernel",
    "ScaledMMLinearKernel",
    "FP8ScaledMMLinearLayerConfig",
    "Int8ScaledMMLinearLayerConfig",
    "ScaledMMLinearLayerConfig",
    "AiterHipbMMPerTokenFp8ScaledMMLinearKernel",
    "AiterPreshuffledPerTokenFp8ScaledMMLinearKernel",
    "AiterPerTokenFp8ScaledMMLinearKernel",
    "AiterTritonPerTensorFp8ScaledMMLinearKernel",
    "NvFp4LinearKernel",
    "NvFp4LinearLayerConfig",
    "AiterInt8ScaledMMLinearKernel",
    "CPUInt8ScaledMMLinearKernel",
    "CutlassFP8ScaledMMLinearKernel",
    "CutlassInt8ScaledMMLinearKernel",
    "FlashInferFP8ScaledMMLinearKernel",
    "ChannelWiseTorchFP8ScaledMMLinearKernel",
    "PerTensorTorchFP8ScaledMMLinearKernel",
    "RowWiseTorchFP8ScaledMMLinearKernel",
    "ROCmFP8ScaledMMLinearKernel",
    "TritonInt8ScaledMMLinearKernel",
    "ZentorchInt8ScaledMMLinearKernel",
    "ZentorchWNA16LinearKernel",
    "MPLinearKernel",
    "MPLinearLayerConfig",
    "ConchLinearKernel",
    "CPUWNA16LinearKernel",
    "CutlassW4A8LinearKernel",
    "Dynamic4bitLinearKernel",
    "ExllamaLinearKernel",
    "RDNAHybridW4A16LinearKernel",
    "RDNAW8A16LinearKernel",
    "MacheteLinearKernel",
    "MarlinLinearKernel",
    "TritonW4A16LinearKernel",
    "XPUW4A8IntLinearKernel",
    "XPUwNa16LinearKernel",
    "init_mxfp8_linear_kernel",
    "Mxfp8LinearKernel",
    "Mxfp8LinearLayerConfig",
    "B12xMxfp8LinearKernel",
    "B12xMxFp4LinearKernel",
    "B12xNvFp4LinearKernel",
    "B12xNvFp4W4A16LinearKernel",
    "init_mxfp4_linear_kernel",
    "MxFp4LinearKernel",
    "MxFp4LinearLayerConfig",
    "MxFp6LinearKernel",
    "MxFp6LinearLayerConfig",
    "init_mxfp6_linear_kernel",
    "EmulationMxfp6LinearKernel",
    "HummingMxFp6LinearKernel",
    "AiterMxfp4LinearKernel",
    "EmulationMxfp4LinearKernel",
    "FlashInferMxFp4LinearKernel",
    "MarlinMxFp4LinearKernel",
    "Rdna3W4A8MxFp4LinearKernel",
    "FlashInferCutedslMxfp8LinearKernel",
    "FlashInferCutlassMxfp8LinearKernel",
    "FlashInferTrtllmMxfp8LinearKernel",
    "MarlinMxfp8LinearKernel",
    "XPUMxFp8LinearKernel",
    "TorchMxFp8LinearKernel",
    "EmulationMxfp8LinearKernel",
    "CutlassNvFp4LinearKernel",
    "EmulationNvFp4LinearKernel",
    "FbgemmNvFp4LinearKernel",
    "FlashInferCuteDslNvFp4LinearKernel",
    "FlashInferCuteDslNvFp4W4A16LinearKernel",
    "FlashInferB12xNvFp4LinearKernel",
    "FlashInferCutlassNvFp4LinearKernel",
    "FlashInferTrtllmNvFp4LinearKernel",
    "FlashInferCudnnNvFp4LinearKernel",
    "MarlinNvFp4LinearKernel",
    "TorchNvFp4LinearKernel",
    "_KernelT",
    "DeepGemmFp8BlockScaledMMKernel",
    "FlashInferFp8DeepGEMMDynamicBlockScaledKernel",
    "B12xFp8BlockScaledMMKernel",
    "B12xTensorFP8ScaledMMLinearKernel",
]
