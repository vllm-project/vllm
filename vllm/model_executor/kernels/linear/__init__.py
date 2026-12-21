# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Linear kernels, grouped by quantization scheme (`fp8`, `int8`, `mxfp4`, ...),
and their selectors. Import kernels from here rather than from the scheme
subpackages; add new kernels and selectors here too.
"""

import dataclasses
from collections.abc import Callable
from typing import Any, TypeVar

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.base import (
    LinearKernel,
    LinearKernelOracle,
    MMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.fp8 import (
    Fp8BlockLinearKernel,
    Fp8LinearKernel,
    Fp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.fp8.aiter import (
    AiterFp8BlockLinearKernel,
    AiterHipbMMPerTokenFp8LinearKernel,
    AiterPerTokenFp8LinearKernel,
    AiterPreshuffledPerTokenFp8LinearKernel,
    AiterTritonPerTensorFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.b12x import (
    B12xFp8BlockLinearKernel,
    B12xTensorFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.cpu import (
    CPUFp8BlockLinearKernel,
    CPUFp8ChannelWiseLinearKernel,
    CPUFp8PerTensorLinearKernel,
    CPUFp8W8A8BlockLinearKernel,
    CPUFp8W8A8LinearKernel,
    CPUFp8W8A16BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.cutlass import (
    CutlassFp8BlockLinearKernel,
    CutlassFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.deep_gemm import (
    DeepGemmFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.flashinfer import (
    FlashInferFp8DeepGemmDynamicBlockLinearKernel,
    FlashInferFp8LinearKernel,
    FlashInferTrtllmFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.humming import (
    HummingFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.marlin import (
    MarlinFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.pytorch import (
    BlockWiseTorchFp8LinearKernel,
    ChannelWiseTorchFp8LinearKernel,
    PerTensorTorchFp8LinearKernel,
    RowWiseTorchFp8LinearKernel,
    TorchW8A16Fp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.rocm import (
    ROCmFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.triton import (
    TritonFp8BlockLinearKernel,
    TritonFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.xpu import (
    XPUFp8BlockLinearKernel,
    XPUFp8W8A16BlockLinearKernel,
    XPUW8A8Fp8LinearKernel,
    XPUW8A16Fp8LinearKernel,
)
from vllm.model_executor.kernels.linear.int8 import (
    Int8LinearKernel,
    Int8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.int8.aiter import (
    AiterInt8LinearKernel,
)
from vllm.model_executor.kernels.linear.int8.cpu import (
    CPUInt8LinearKernel,
)
from vllm.model_executor.kernels.linear.int8.cutlass import (
    CutlassInt8LinearKernel,
)
from vllm.model_executor.kernels.linear.int8.humming import (
    HummingInt8LinearKernel,
)
from vllm.model_executor.kernels.linear.int8.triton import (
    TritonInt8LinearKernel,
)
from vllm.model_executor.kernels.linear.int8.zentorch import (
    ZentorchInt8LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.aiter_hipb_w4a16 import (
    AiterHipbW4A16LinearKernel,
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
from vllm.model_executor.kernels.linear.mixed_precision.humming import (
    HummingLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.machete import (
    MacheteLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.pytorch import (
    TorchInt4W4A16LinearKernel,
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
from vllm.model_executor.kernels.linear.mxfp4.cpu import (
    CPUMxFp4LinearKernel,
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
from vllm.model_executor.kernels.linear.mxfp4.rdna4_flydsl import (
    Rdna4Mxfp4EmulationLinearKernel,
    Rdna4Mxfp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.xpu import (
    XPUMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4.zentorch import (
    ZentorchMxFp4LinearKernel,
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
    kNvfp4Static,
)
from vllm.platforms import PlatformEnum, current_platform
from vllm.scalar_type import scalar_types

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
        B12xFp8BlockLinearKernel,
        B12xMxFp4LinearKernel,
        B12xMxfp8LinearKernel,
        B12xNvFp4LinearKernel,
        B12xNvFp4W4A16LinearKernel,
        B12xTensorFp8LinearKernel,
    },
    "cutlass": {
        CutlassInt8LinearKernel,
        CutlassFp8LinearKernel,
        CutlassFp8BlockLinearKernel,
        CutlassW4A8LinearKernel,
        CutlassNvFp4LinearKernel,
    },
    "flashinfer_cutlass": {
        FlashInferFp8LinearKernel,
        FlashInferFp8DeepGemmDynamicBlockLinearKernel,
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
        FlashInferTrtllmFp8BlockLinearKernel,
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
        HummingFp8LinearKernel,
        HummingInt8LinearKernel,
        HummingLinearKernel,
        HummingMxfp8LinearKernel,
        HummingMxFp4LinearKernel,
        HummingMxFp6LinearKernel,
        HummingNvFp4LinearKernel,
    },
    "marlin": {
        MarlinFp8LinearKernel,
        MarlinLinearKernel,
        MarlinMxfp8LinearKernel,
        MarlinNvFp4LinearKernel,
        MarlinMxFp4LinearKernel,
    },
    "triton": {
        TritonInt8LinearKernel,
        TritonFp8BlockLinearKernel,
        TritonW4A16LinearKernel,
    },
    "deep_gemm": {
        DeepGemmFp8BlockLinearKernel,
        DeepGemmMxfp8BmmLinearKernel,
    },
    "torch": {
        PerTensorTorchFp8LinearKernel,
        ChannelWiseTorchFp8LinearKernel,
        RowWiseTorchFp8LinearKernel,
        BlockWiseTorchFp8LinearKernel,
        TorchW8A16Fp8LinearKernel,
        TorchInt4W4A16LinearKernel,
        TorchMxFp4LinearKernel,
        TorchMxFp8LinearKernel,
        TorchNvFp4LinearKernel,
    },
    "aiter": {
        AiterInt8LinearKernel,
        AiterFp8BlockLinearKernel,
        AiterPerTokenFp8LinearKernel,
        AiterPreshuffledPerTokenFp8LinearKernel,
        AiterTritonPerTensorFp8LinearKernel,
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
    "flydsl": {
        Rdna4Mxfp4LinearKernel,
    },
    "emulation": {
        EmulationMxfp8LinearKernel,
        EmulationNvFp4LinearKernel,
        EmulationMxfp6LinearKernel,
        EmulationMxfp4LinearKernel,
        Rdna4Mxfp4EmulationLinearKernel,
    },
    "xpu": {
        XPUW8A8Fp8LinearKernel,
        XPUFp8BlockLinearKernel,
    },
    "xpu_woq": {
        XPUW8A16Fp8LinearKernel,
        XPUFp8W8A16BlockLinearKernel,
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
_POSSIBLE_INT8_KERNELS: dict[PlatformEnum, list[type[Int8LinearKernel]]] = {
    PlatformEnum.CPU: [ZentorchInt8LinearKernel, CPUInt8LinearKernel],
    PlatformEnum.CUDA: [
        CutlassInt8LinearKernel,
        TritonInt8LinearKernel,
        HummingInt8LinearKernel,
    ],
    PlatformEnum.ROCM: [AiterInt8LinearKernel, TritonInt8LinearKernel],
    PlatformEnum.XPU: [TritonInt8LinearKernel],
}

# in priority/performance order (when available)
_POSSIBLE_FP8_KERNELS: dict[PlatformEnum, list[type[Fp8LinearKernel]]] = {
    PlatformEnum.CUDA: [
        FlashInferFp8LinearKernel,
        CutlassFp8LinearKernel,
        B12xTensorFp8LinearKernel,
        PerTensorTorchFp8LinearKernel,
        ChannelWiseTorchFp8LinearKernel,
        MarlinFp8LinearKernel,
        HummingFp8LinearKernel,
    ],
    PlatformEnum.ROCM: [
        AiterHipbMMPerTokenFp8LinearKernel,
        AiterPreshuffledPerTokenFp8LinearKernel,
        AiterPerTokenFp8LinearKernel,
        AiterTritonPerTensorFp8LinearKernel,
        ROCmFp8LinearKernel,
        PerTensorTorchFp8LinearKernel,
        RowWiseTorchFp8LinearKernel,
        ChannelWiseTorchFp8LinearKernel,
    ],
    PlatformEnum.CPU: [
        CPUFp8W8A8LinearKernel,
        CPUFp8PerTensorLinearKernel,
        CPUFp8ChannelWiseLinearKernel,
        PerTensorTorchFp8LinearKernel,
        ChannelWiseTorchFp8LinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUW8A16Fp8LinearKernel,
        XPUW8A8Fp8LinearKernel,
        PerTensorTorchFp8LinearKernel,
        RowWiseTorchFp8LinearKernel,
        ChannelWiseTorchFp8LinearKernel,
    ],
}


# in priority/performance order (when available)
_POSSIBLE_FP8_BLOCK_KERNELS: dict[
    PlatformEnum, list[type[Fp8BlockLinearKernel | Fp8LinearKernel]]
] = {
    PlatformEnum.CUDA: [
        FlashInferFp8DeepGemmDynamicBlockLinearKernel,
        DeepGemmFp8BlockLinearKernel,
        FlashInferTrtllmFp8BlockLinearKernel,
        CutlassFp8BlockLinearKernel,
        B12xFp8BlockLinearKernel,
        MarlinFp8LinearKernel,
        HummingFp8LinearKernel,
        TritonFp8BlockLinearKernel,
        BlockWiseTorchFp8LinearKernel,
    ],
    PlatformEnum.ROCM: [
        AiterFp8BlockLinearKernel,
        TritonFp8BlockLinearKernel,
    ],
    PlatformEnum.CPU: [
        CPUFp8W8A8BlockLinearKernel,  # W8A8 preferred; falls back to W8A16 below
        CPUFp8BlockLinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUFp8W8A16BlockLinearKernel,
        XPUFp8BlockLinearKernel,
        TritonFp8BlockLinearKernel,
        BlockWiseTorchFp8LinearKernel,
    ],
}

_POSSIBLE_WFP8A16_KERNELS: dict[PlatformEnum, list[type[Fp8LinearKernel]]] = {
    PlatformEnum.CUDA: [
        HummingFp8LinearKernel,
        MarlinFp8LinearKernel,
    ],
    PlatformEnum.ROCM: [
        TorchW8A16Fp8LinearKernel,
    ],
    PlatformEnum.CPU: [
        CPUFp8W8A16BlockLinearKernel,
        CPUFp8ChannelWiseLinearKernel,
        TorchW8A16Fp8LinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUW8A16Fp8LinearKernel,
    ],
}

# in priority/performance order (when available)
_POSSIBLE_KERNELS: dict[PlatformEnum, list[type[MPLinearKernel]]] = {
    PlatformEnum.CUDA: [
        CutlassW4A8LinearKernel,
        MacheteLinearKernel,
        MarlinLinearKernel,
        ConchLinearKernel,
        HummingLinearKernel,
        TritonW4A16LinearKernel,
    ],
    PlatformEnum.ROCM: [
        AiterHipbW4A16LinearKernel,
        RDNA3W4A16LinearKernel,
        RDNAHybridW4A16LinearKernel,
        RDNAW8A16LinearKernel,
        TritonW4A16LinearKernel,
        ConchLinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUW4A8IntLinearKernel,
        XPUwNa16LinearKernel,
        TorchInt4W4A16LinearKernel,
        TritonW4A16LinearKernel,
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
        Rdna4Mxfp4LinearKernel,
        Rdna3W4A8MxFp4LinearKernel,
        AiterMxfp4LinearKernel,
        Rdna4Mxfp4EmulationLinearKernel,
        EmulationMxfp4LinearKernel,
    ],
    PlatformEnum.CPU: [
        ZentorchMxFp4LinearKernel,
        CPUMxFp4LinearKernel,
    ],
    PlatformEnum.XPU: [
        XPUMxFp4LinearKernel,
        TorchMxFp4LinearKernel,
    ],
}

_KernelT = TypeVar("_KernelT", bound=LinearKernel)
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
) -> Callable[[type[_LinearKernelT]], str | None]:
    def check(kernel_cls: type[_LinearKernelT]) -> str | None:
        if kernel_cls._supports_quant_scheme(weight_key, activation_key):
            return None
        return f"quantization scheme {weight_key}x{activation_key} not supported"

    return check


def _first_usable_kernel(
    kernels: list[type[_LinearKernelT]],
    config: Any,
    activation_quant_key: QuantKey | None,
    extra_check: Callable[[type[_LinearKernelT]], str | None] | None = None,
) -> tuple[type[_LinearKernelT] | None, list[str]]:
    """The first kernel in priority order that is enabled, supported, implements
    `config` and may run `activation_quant_key`, plus why earlier ones were skipped."""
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

        can_implement, reason = kernel_cls.can_implement(config)
        if not can_implement:
            failure_reasons.append(f"{kernel_cls.__name__}: {reason}")
            continue

        if reason := _check_activation_fallback(kernel_cls, activation_quant_key):
            failure_reasons.append(reason)
            continue

        return kernel_cls, failure_reasons
    return None, failure_reasons


def _int8_activation_quant_key(config: Int8LinearLayerConfig) -> QuantKey:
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
        "FP8 or INT8 linear layer. Reasons: \n" + "\n".join(failure_reason_list)
    )


def init_fp8_linear_kernel(
    activation_quant_key: QuantKey,
    weight_quant_key: QuantKey,
    input_dtype: torch.dtype,
    out_dtype: torch.dtype,
    weight_shape: tuple[int, int],
    force_kernel: type[Fp8LinearKernel] | None = None,
    module_name: str | None = None,
    activation_scale_ue8m0: bool = False,
) -> Fp8LinearKernel | Fp8BlockLinearKernel:
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeFp8LinearKernel()

    scaled_mm_linear_kernel_config = Fp8LinearLayerConfig(
        weight_quant_key=weight_quant_key,
        activation_quant_key=activation_quant_key,
        input_dtype=input_dtype,
        out_dtype=out_dtype,
        weight_shape=weight_shape,
        activation_scale_ue8m0=activation_scale_ue8m0,
    )

    if activation_quant_key.scale.group_shape.is_per_group():
        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_rocm() or current_platform.is_xpu()
        ):
            force_kernel = _batch_invariant_fp8_kernel(
                TritonFp8BlockLinearKernel,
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

        # only MarlinFp8LinearKernel is a type of Fp8LinearKernel.
        if issubclass(kernel_type, Fp8LinearKernel):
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
                TritonFp8LinearKernel,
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
    kernel: Fp8LinearKernel | Fp8BlockLinearKernel,
) -> bool:
    """Whether a row's output from the kernel is independent of the other rows."""
    # Weight-only here, and Humming honors VLLM_BATCH_INVARIANT itself.
    if isinstance(kernel, HummingFp8LinearKernel):
        return True
    if not isinstance(kernel, (CutlassFp8LinearKernel, TritonFp8LinearKernel)):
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
) -> Int8LinearKernel:
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeInt8LinearKernel()

    config = Int8LinearLayerConfig(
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
    if (
        compute_capability in (120, 121)
        and config.weight_type == scalar_types.uint4b8
        and config.group_size == 128
        and not config.zero_points
        and config.act_type == torch.bfloat16
        and HummingLinearKernel in platform_kernels
        and MarlinLinearKernel in platform_kernels
    ):
        platform_kernels = [k for k in platform_kernels if k is not HummingLinearKernel]
        platform_kernels.insert(
            platform_kernels.index(MarlinLinearKernel), HummingLinearKernel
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
    *,
    has_static_input_scale: bool = False,
) -> MxFp4LinearKernel:
    """Select and instantiate the best MXFP4 linear kernel for the
    current platform.

    Returns a placeholder for requantization sources, which have no kernel."""
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeMxFp4LinearKernel()

    activation_quant_key = _resolve_linear_activation_key(activation_quant_key)
    platform = current_platform._enum
    possible = list(_POSSIBLE_MXFP4_KERNELS.get(platform, []))
    if platform is PlatformEnum.ROCM:
        from vllm.platforms.rocm import on_rdna4

        rdna4_kernels = (Rdna4Mxfp4LinearKernel, Rdna4Mxfp4EmulationLinearKernel)
        possible = [k for k in possible if k not in rdna4_kernels or on_rdna4()]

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

    config = MxFp4LinearLayerConfig(
        activation_quant_key=activation_quant_key,
        has_static_input_scale=has_static_input_scale,
        activation_override_is_set=_user_linear_activation_override_is_set(),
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
    force_kernel: type[Fp8LinearKernel] | None = None,
    module_name: str | None = None,
) -> Fp8LinearKernel:
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeFp8LinearKernel()

    config = Fp8LinearLayerConfig(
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
    activation_quant_key: QuantKey | None = kNvfp4Dynamic,
    act_dtype: torch.dtype | None = None,
    partition_weight_shape: tuple[int, int] | None = None,
    *,
    _ignore_linear_backend: bool = False,
) -> NvFp4LinearKernel:
    """Select and instantiate the best NVFP4 linear kernel for the
    current platform.

    Args:
        activation_quant_key: `kNvfp4Dynamic` for W4A4, `None` for
            weight-only (W4A16).
        act_dtype: Activation dtype of a W4A16 layer, so that BF16-only
            kernels are skipped for FP16 models. None if unknown.
        partition_weight_shape: (in, out) features of this rank's weight
            shard, so that kernels with alignment limits are skipped for
            layers they cannot run. None if unknown.
        _ignore_linear_backend: Select as if --linear-backend were "auto".
            Used for a layer whose shape the requested backend cannot run.

    Returns:
        The kernel, or a placeholder for requantization sources, which have
        no kernel.

    """
    # TODO: migrate to oracle base method.
    if LinearKernelOracle.maybe_skip_for_requantization_source():
        return FakeNvFp4LinearKernel()

    checkpoint_activation_key = activation_quant_key
    checkpoint_a16 = activation_quant_key is None
    activation_quant_key = _resolve_linear_activation_key(activation_quant_key)
    use_a16 = activation_quant_key is None
    if checkpoint_a16 and not use_a16:
        raise ValueError(
            f"quantization_config.linear.activation={activation_quant_key} "
            "is not supported on weight-only NVFP4 layers"
        )
    scheme_check = _quant_scheme_check(kNvfp4Static, activation_quant_key)

    config = NvFp4LinearLayerConfig(
        act_dtype=act_dtype,
        activation_quant_key=activation_quant_key,
        partition_weight_shape=partition_weight_shape,
    )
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
    linear_backend = (
        "auto"
        if _ignore_linear_backend
        else _get_linear_backend(quantization=quantization)
    )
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
    elif linear_backend == "auto" and use_a16:
        _cc = current_platform.get_device_capability()
        compute_capability = _cc.to_int() if _cc is not None else None
        # Weight-only: prefer FlashInfer CuTe-DSL W4A16 on SM100/103, Humming
        # on SM120/121, Humming then Marlin where Humming is preferred, and Marlin
        # elsewhere.
        cutedsl_ok, _ = FlashInferCuteDslNvFp4W4A16LinearKernel.is_supported(
            compute_capability
        )
        cutedsl_ok = (
            cutedsl_ok
            and FlashInferCuteDslNvFp4W4A16LinearKernel.can_implement(config)[0]
        )
        humming_ok = (
            compute_capability in (120, 121)
            and HummingNvFp4LinearKernel.is_supported(compute_capability)[0]
            and HummingNvFp4LinearKernel.can_implement(config)[0]
        )
        if compute_capability in (100, 103) and cutedsl_ok:
            force_kernel = FlashInferCuteDslNvFp4W4A16LinearKernel
        elif humming_ok:
            force_kernel = HummingNvFp4LinearKernel
        elif not prefers_humming(compute_capability):
            force_kernel = MarlinNvFp4LinearKernel

    if force_kernel is not None:
        if use_a16 and force_kernel not in a16_kernels:
            raise ValueError(f"{force_kernel.__name__} does not support W4A16")
        kernel_cls, failure_reasons = _first_usable_kernel(
            [force_kernel], config, activation_quant_key, scheme_check
        )
        if kernel_cls is None:
            raise ValueError(
                f"Forced NVFP4 kernel {force_kernel.__name__} is not "
                f"supported: {'; '.join(failure_reasons)}"
            )
        logger.debug_once("Using %s for NVFP4 GEMM", kernel_cls.__name__)
        return kernel_cls(config)

    # Auto-select from registry (or --linear-backend filtered).
    platform = current_platform._enum
    possible = list(_POSSIBLE_NVFP4_KERNELS.get(platform, []))
    if use_a16:
        possible = [kernel for kernel in possible if kernel in a16_kernels]

    # Apply --linear-backend filtering when set.
    filtered = (
        prioritize_humming(possible, None)
        if _ignore_linear_backend
        else _resolve_backend_kernels(possible, "NVFP4", quantization=quantization)
    )

    kernel_cls: type[NvFp4LinearKernel] | None
    kernel_cls, failure_reasons = _first_usable_kernel(
        filtered, config, activation_quant_key, scheme_check
    )
    if (
        kernel_cls is None
        and linear_backend != "auto"
        and partition_weight_shape is not None
        and _first_usable_kernel(
            filtered,
            dataclasses.replace(config, partition_weight_shape=None),
            activation_quant_key,
            scheme_check,
        )[0]
        is not None
    ):
        # The requested backend runs this NVFP4 layer type, but not at this
        # layer's shape. Select this layer exactly as --linear-backend auto
        # would, including its per-architecture preferences.
        logger.warning_once(
            "--linear-backend=%s cannot implement the NVFP4 linear layer with "
            "weight shape %s (%s); using automatic selection for this layer.",
            linear_backend,
            partition_weight_shape,
            "; ".join(failure_reasons),
        )
        return init_nvfp4_linear_kernel(
            activation_quant_key=checkpoint_activation_key,
            act_dtype=act_dtype,
            partition_weight_shape=partition_weight_shape,
            _ignore_linear_backend=True,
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
    "Fp8LinearKernel",
    "Int8LinearKernel",
    "Fp8LinearLayerConfig",
    "Int8LinearLayerConfig",
    "AiterHipbMMPerTokenFp8LinearKernel",
    "AiterPreshuffledPerTokenFp8LinearKernel",
    "AiterPerTokenFp8LinearKernel",
    "AiterTritonPerTensorFp8LinearKernel",
    "NvFp4LinearKernel",
    "NvFp4LinearLayerConfig",
    "AiterInt8LinearKernel",
    "CPUInt8LinearKernel",
    "CutlassFp8LinearKernel",
    "CutlassInt8LinearKernel",
    "FlashInferFp8LinearKernel",
    "ChannelWiseTorchFp8LinearKernel",
    "TorchW8A16Fp8LinearKernel",
    "PerTensorTorchFp8LinearKernel",
    "RowWiseTorchFp8LinearKernel",
    "ROCmFp8LinearKernel",
    "TritonInt8LinearKernel",
    "ZentorchInt8LinearKernel",
    "ZentorchWNA16LinearKernel",
    "MPLinearKernel",
    "MPLinearLayerConfig",
    "AiterHipbW4A16LinearKernel",
    "ConchLinearKernel",
    "CPUWNA16LinearKernel",
    "CutlassW4A8LinearKernel",
    "Dynamic4bitLinearKernel",
    "RDNAHybridW4A16LinearKernel",
    "RDNAW8A16LinearKernel",
    "MacheteLinearKernel",
    "MarlinLinearKernel",
    "TorchInt4W4A16LinearKernel",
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
    "DeepGemmFp8BlockLinearKernel",
    "FlashInferFp8DeepGemmDynamicBlockLinearKernel",
    "FlashInferTrtllmFp8BlockLinearKernel",
    "B12xFp8BlockLinearKernel",
    "B12xTensorFp8LinearKernel",
]
