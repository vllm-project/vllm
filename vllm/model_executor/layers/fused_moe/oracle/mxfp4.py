# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from enum import Enum
from typing import TYPE_CHECKING, Union

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_CUTEDSL,
    FLASHINFER_MOE_EP_DEEP_GEMM,
    MoEBackend,
)
from vllm.config.quantization import user_activation_override
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
    RoutingMethodType,
    mxfp4_mxfp8_moe_quant_config,
    mxfp4_w4a8_moe_quant_config,
    mxfp4_w4a16_moe_quant_config,
    ocp_mx_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.base import (
    MoEKernelOracle,
    make_moe_kernel,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    swap_w13_to_w31,
)
from vllm.model_executor.layers.quantization.utils.humming import prioritize_humming
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    _swizzle_mxfp4,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    mx_scale_kwargs as _mx_scale_kwargs,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_BLOCK_SIZE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
    kMxfp4DynamicMixed,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8DynamicMixed,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import all_close_1d
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.import_utils import get_triton_kernels_version
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.utils.humming import BaseInputSchema


logger = init_logger(__name__)

triton_kernels_version = get_triton_kernels_version()

if triton_kernels_version is not None:
    try:
        if triton_kernels_version == "3.8":
            from triton_kernels.matmul import FlexCtx, PrecisionConfig
        else:
            from triton_kernels.matmul_ogs import FlexCtx, PrecisionConfig
    except (ImportError, AttributeError) as e:
        logger.error(
            "Failed to import Triton kernels. Please make sure your triton "
            "version is compatible. Error: %s",
            e,
        )


def store_params_in_triton(layer: torch.nn.Module, **tensors) -> None:
    """Back each loaded param and its triton_kernels tensor by one storage, so the
    param keeps its loaded bytes without a second copy of the data."""
    for name, tensor in tensors.items():
        replace_parameter(layer, name, tensor.storage.data)
        tensor.storage.data = getattr(layer, name).data


def triton_weight(layer: torch.nn.Module, name: str):
    """The triton_kernels tensor stored for weight `name`, else the param."""
    return getattr(layer, f"{name}_triton", getattr(layer, name))


def _pack_deepgemm_mxfp4_scales(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_weight_scale_block,
    )

    num_experts = w13_weight.shape[0]
    intermediate_size_2 = w13_weight.shape[1]  # = intermediate*2
    hidden_size = w13_weight.shape[2] * 2  # weight is FP4-packed
    intermediate_size = w2_weight.shape[2] * 2  # weight is FP4-packed
    block_shape = (1, 32)  # MXFP4 block (per-row, K=32)

    return (
        deepgemm_post_process_weight_scale_block(
            ws=w13_weight_scale.data,
            mn=intermediate_size_2,
            k=hidden_size,
            quant_block_shape=block_shape,
            num_groups=num_experts,
        ),
        deepgemm_post_process_weight_scale_block(
            ws=w2_weight_scale.data,
            mn=hidden_size,
            k=intermediate_size,
            quant_block_shape=block_shape,
            num_groups=num_experts,
        ),
    )


def _swizzle_cutlass_mxfp4_scales(scale: torch.Tensor) -> torch.Tensor:
    """Swizzle [E, N, K // 32] block scales into the CUTLASS tiled layout."""
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        swizzle_mxfp4_scales,
    )

    n, scale_k = scale.shape[1:]
    return torch.stack(
        [swizzle_mxfp4_scales(s, n, scale_k * 32).reshape(n, scale_k) for s in scale]
    )


class Mxfp4MoeBackend(Enum):
    # No oracle-selected kernel backend. Used for:
    # - Quark OCP-MX MoE schemes without an oracle backend, which fall back to
    #   EMULATION (`QuarkOCP_MX_MoEMethod`);
    # - online MXFP4 with no kernel, which only quantizes and pads the weights
    #   (`Mxfp4OnlineMoEMethod`, `Mxfp4MoEMethod` skip kernel setup);
    # - requantization sources (checkpoint methods that only dequantize weights
    #   for an online method), see `MoEKernelOracle.placeholder_backend`.
    NONE = "None"
    # b12x backends
    B12X_MXFP4_MXFP8 = "B12X_MXFP4_MXFP8"
    B12X_MXFP4_BF16 = "B12X_MXFP4_BF16"
    # DeepGEMM FP8xFP4 backend (SM100+)
    DEEPGEMM_MXFP4 = "DEEPGEMM_MXFP4"
    # FlashInfer TRTLLM backends
    FLASHINFER_TRTLLM_MXFP4_MXFP8 = "FLASHINFER_TRTLLM_MXFP4_MXFP8"
    FLASHINFER_TRTLLM_MXFP4_BF16 = "FLASHINFER_TRTLLM_MXFP4_BF16"
    # FlashInfer CUTLASS backends
    FLASHINFER_CUTLASS_MXFP4_MXFP8 = "FLASHINFER_CUTLASS_MXFP4_MXFP8"
    FLASHINFER_CUTLASS_MXFP4_BF16 = "FLASHINFER_CUTLASS_MXFP4_BF16"
    # vLLM's own CUTLASS W4A4 kernel (not the FlashInfer CUTLASS ones above)
    CUTLASS_MXFP4_MXFP4 = "CUTLASS_MXFP4_MXFP4"
    # Marlin
    BATCHED_MARLIN = "BATCHED_MARLIN"
    MARLIN = "MARLIN"
    # ROCm AITER backends
    AITER_MXFP4_BF16 = "AITER_MXFP4_BF16"  # BF16 activations (pinned)
    AITER_MXFP4_MXFP8 = "AITER_MXFP4_MXFP8"  # MXFP8 activations (pinned)
    AITER_MXFP4_A_MIXED_MXFP8 = "AITER_MXFP4_A_MIXED_MXFP8"  # Interleaved
    AITER_MXFP4_A_MIXED_MXFP4 = "AITER_MXFP4_A_MIXED_MXFP4"  # Separated SwiGLU
    # Legacy alias, resolves to the CK kernel. New code should name
    # aiter backends explicitly.
    AITER = "AITER_MXFP4_BF16"
    # W4A16: aiter Triton moe_gemm_a16w4 kernel (gfx942/gfx950/gfx1250)
    AITER_TRITON_MXFP4_BF16 = "AITER_TRITON_MXFP4_BF16"
    AITER_FLYDSL_MXFP4_MXFP8 = "AITER_FLYDSL_MXFP4_MXFP8"  # gfx1250
    AITER_FLYDSL_MXFP4_MXFP4 = "AITER_FLYDSL_MXFP4_MXFP4"  # gfx1250
    AITER_MXFP4_FP8 = "AITER_MXFP4_FP8"  # W4A8: triton kernel
    AITER_MXFP4_MXFP4 = "AITER_MXFP4_MXFP4"  # W4A4: CK kernel (gfx950)
    # W4A4: aiter Triton/Gluon moe_gemm_a4w4 kernel (gfx1250)
    AITER_TRITON_MXFP4_MXFP4 = "AITER_TRITON_MXFP4_MXFP4"
    # Triton
    TRITON = "TRITON"
    TRITON_UNFUSED = "TRITON_UNFUSED"
    # XPU
    XPU = "XPU"
    # CPU
    CPU = "CPU"
    # Emulation
    EMULATION = "EMULATION"
    # Humming
    HUMMING = "HUMMING"
    # FlashInfer MoE-EP megakernels: routing outside, dispatch/GEMMs/combine fused.
    FLASHINFER_MOE_EP_CUTEDSL = "FLASHINFER_MOE_EP_CUTEDSL"
    FLASHINFER_MOE_EP_DEEP_GEMM = "FLASHINFER_MOE_EP_DEEP_GEMM"


AITER_SITUV2_BACKENDS = (
    Mxfp4MoeBackend.AITER_MXFP4_BF16,
    Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
    Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
)

AITER_FLYDSL_MXFP4_BACKENDS = (
    Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_MXFP8,
    Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_MXFP4,
)

# `AiterMxfp4Experts` using `GateMode.INTERLEAVE`.
AITER_INTERLEAVED_MXFP4_BACKENDS = (
    Mxfp4MoeBackend.AITER_MXFP4_BF16,
    Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
    Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8,
)

# `AiterMxfp4Experts` using `GateMode.SEPARATED`.
AITER_SEPARATED_MXFP4_BACKENDS = (
    Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
    Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4,
)


def _aiter_mxfp4_internal_activation_quant(
    backend: Mxfp4MoeBackend,
    activation: MoEActivation | None,
    use_mxfp4_w4a4_dsv4: bool,
) -> bool:
    """Whether vLLM hands AITER unquantized activations, which AITER quantizes
    to the backend's dtype (`q_dtype_a`) inside its kernel. These backends share
    the AITER-shuffled weight layout, 128 alignment and the W4A16 quant config.
    Native W4A4 (`AITER_MXFP4_MXFP4` otherwise) instead takes activations
    quantized to MXFP4 by vLLM (MoRI EPv1) on the CK W4A4 layout."""
    return backend in AITER_INTERLEAVED_MXFP4_BACKENDS or (
        backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP4
        and (activation == MoEActivation.SITU or use_mxfp4_w4a4_dsv4)
    )


# Backends that share the same TRTLLM weight format
TRTLLM_BACKENDS = (
    Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
    Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
)

TRITON_BACKENDS = (
    Mxfp4MoeBackend.TRITON,
    Mxfp4MoeBackend.TRITON_UNFUSED,
    # aiter Triton W4A16 shares the triton_kernels weight format
    Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
)


def _gfx1250_mx_scale_kwidth(
    mxfp4_backend: Mxfp4MoeBackend, activation: MoEActivation | None
) -> int:
    """Scale swizzle kwidth for gfx1250; must match the consuming aiter kernel."""
    if (
        mxfp4_backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16
        and activation != MoEActivation.SILU
    ):
        return 8
    return 4


B12X_BACKENDS = (
    Mxfp4MoeBackend.B12X_MXFP4_MXFP8,
    Mxfp4MoeBackend.B12X_MXFP4_BF16,
)

# Megakernels consume the checkpoint's MXFP4 tensors through the shared
# FlashInfer MoE-EP adapter; vLLM does not convert their weight layout.
FLASHINFER_MOE_EP_MXFP4_BACKENDS = (
    Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
    Mxfp4MoeBackend.FLASHINFER_MOE_EP_DEEP_GEMM,
)


def backend_to_kernel_cls(
    backend: Mxfp4MoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    if backend in B12X_BACKENDS:
        from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

        return [B12xExperts]

    elif backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
            DeepGemmFP4Experts,
        )

        return [DeepGemmFP4Experts]

    elif backend in (
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
    ):
        from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
            TrtLlmMxfp4ExpertsModular,
            TrtLlmMxfp4ExpertsMonolithic,
            TrtLlmMxfp4Mxfp8ExpertsModular,
        )

        # NOTE: prefer Monolithic > Modular, so return Monolithic first.
        return [
            TrtLlmMxfp4ExpertsMonolithic,
            TrtLlmMxfp4Mxfp8ExpertsModular,
            TrtLlmMxfp4ExpertsModular,
        ]

    elif backend in (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    ):
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (  # noqa: E501
            FlashInferExperts,
        )

        return [FlashInferExperts]

    elif backend == Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
            CutlassExpertsMxfp4,
        )

        return [CutlassExpertsMxfp4]

    elif backend == Mxfp4MoeBackend.TRITON:
        from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (  # noqa: E501
            OAITritonExperts,
            OAITritonMxfp4ExpertsMonolithic,
        )

        # NOTE: prefer Monolithic > Modular, so return Monolithic first.
        return [OAITritonMxfp4ExpertsMonolithic, OAITritonExperts]

    elif backend == Mxfp4MoeBackend.TRITON_UNFUSED:
        from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (  # noqa: E501
            UnfusedOAITritonExperts,
        )

        return [UnfusedOAITritonExperts]

    elif backend == Mxfp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            BatchedHummingGroupedExperts,
            HummingGroupedExperts,
            HummingIndexedExperts,
        )

        return [
            BatchedHummingGroupedExperts,
            HummingGroupedExperts,
            HummingIndexedExperts,
        ]

    elif backend == Mxfp4MoeBackend.MARLIN:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )

        return [MarlinExperts]

    elif backend == Mxfp4MoeBackend.BATCHED_MARLIN:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            BatchedMarlinExperts,
        )

        return [BatchedMarlinExperts]

    elif backend in (
        *AITER_INTERLEAVED_MXFP4_BACKENDS,
        *AITER_SEPARATED_MXFP4_BACKENDS,
    ):
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterMxfp4Experts,
        )

        return [AiterMxfp4Experts]

    elif backend in AITER_FLYDSL_MXFP4_BACKENDS:
        from vllm.model_executor.layers.fused_moe.experts.aiter_flydsl_mxfp4_moe import (  # noqa: E501
            AiterFlydslMxfp4Experts,
        )

        return [AiterFlydslMxfp4Experts]

    elif backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
            AiterW4A16ExpertsMonolithic,
        )

        return [AiterW4A16ExpertsMonolithic]

    elif backend == Mxfp4MoeBackend.AITER_MXFP4_FP8:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
            AiterW4A8ExpertsMonolithic,
        )

        return [AiterW4A8ExpertsMonolithic]

    elif backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4:
        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
            AiterW4A4Experts,
            AiterW4A4ExpertsMonolithic,
        )

        return [AiterW4A4ExpertsMonolithic, AiterW4A4Experts]

    elif backend == Mxfp4MoeBackend.XPU:
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExpertsMxFp4

        return [XPUExpertsMxFp4]

    elif backend == Mxfp4MoeBackend.CPU:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import CPUExpertsMxfp4

        return [CPUExpertsMxfp4]

    elif backend == Mxfp4MoeBackend.EMULATION:
        from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
            OCP_MXQuantizationEmulationTritonExperts,
        )

        return [OCP_MXQuantizationEmulationTritonExperts]

    elif backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (  # noqa: E501
            FlashInferMoeEpExperts,
        )

        return [FlashInferMoeEpExperts]

    else:
        raise ValueError(f"Unknown MXFP4 MoE backend: {backend.value}")


def map_mxfp4_backend(runner_backend: MoEBackend) -> list[Mxfp4MoeBackend]:
    """Map a moe_backend string to its candidate Mxfp4MoeBackends.

    Vendor families return all activation variants; the caller picks one
    via `activation_key` and `is_supported_config`.
    """
    mapping: dict[str, list[Mxfp4MoeBackend]] = {
        "b12x": list(B12X_BACKENDS),
        "cutlass": [Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4],
        "deep_gemm": [Mxfp4MoeBackend.DEEPGEMM_MXFP4],
        "flashinfer_trtllm": [
            Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
            Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        ],
        "flashinfer_trtllm_afp8": [Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8],
        "flashinfer_cutlass": [
            Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
            Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        ],
        "flashinfer_cutlass_afp8": [Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8],
        "flashinfer_moe_ep_cutedsl": [Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL],
        "flashinfer_moe_ep_mega_deep_gemm": [
            Mxfp4MoeBackend.FLASHINFER_MOE_EP_DEEP_GEMM
        ],
        "triton": [Mxfp4MoeBackend.TRITON],
        "triton_unfused": [Mxfp4MoeBackend.TRITON_UNFUSED],
        "humming": [Mxfp4MoeBackend.HUMMING],
        "marlin": [Mxfp4MoeBackend.MARLIN],
        "aiter": [
            Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
            Mxfp4MoeBackend.AITER_MXFP4_BF16,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
            Mxfp4MoeBackend.AITER_MXFP4_FP8,
            Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4,
            Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
            Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8,
        ],
        "aiter_triton_mxfp4_bf16": [Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16],
        "aiter_mxfp4_a_mixed_mxfp4": [Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4],
        "aiter_mxfp4_a_mixed_mxfp8": [Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8],
        "aiter_mxfp4_bf16": [Mxfp4MoeBackend.AITER_MXFP4_BF16],
        "aiter_mxfp4_mxfp8": [Mxfp4MoeBackend.AITER_MXFP4_MXFP8],
        "aiter_mxfp4_fp8": [Mxfp4MoeBackend.AITER_MXFP4_FP8],
        "aiter_triton_mxfp4_mxfp4": [Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4],
        "aiter_mxfp4_mxfp4": [Mxfp4MoeBackend.AITER_MXFP4_MXFP4],
        "aiter_flydsl_mxfp4": list(AITER_FLYDSL_MXFP4_BACKENDS),
        "aiter_flydsl_mxfp4_bf16": list(AITER_FLYDSL_MXFP4_BACKENDS),  # Legacy alias.
        "aiter_flydsl_mxfp4_mxfp8": [Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_MXFP8],
        "aiter_flydsl_mxfp4_mxfp4": [Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_MXFP4],
        "xpu": [Mxfp4MoeBackend.XPU],
        "cpu": [Mxfp4MoeBackend.CPU],
        "emulation": [Mxfp4MoeBackend.EMULATION],
    }
    if backends := mapping.get(runner_backend):
        return backends
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for MXFP4 MoE. "
        f"Expected one of {list(mapping.keys())}."
    )


def _get_priority_backends_for_gpt_oss() -> list[Mxfp4MoeBackend]:
    """Available backends in priority order, BF16-act variant before
    activation-quantized variant within each vendor family."""
    if current_platform.is_xpu():
        return [Mxfp4MoeBackend.XPU]

    _AVAILABLE_BACKENDS = [
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8,
        Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
        Mxfp4MoeBackend.AITER_MXFP4_FP8,
        Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4,
        Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        Mxfp4MoeBackend.TRITON,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
        Mxfp4MoeBackend.DEEPGEMM_MXFP4,
        # TRITON_UNFUSED has bug with MTP support
        # TODO re-enable after kernel is fixed
        # TRITON_UNFUSED
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
        Mxfp4MoeBackend.HUMMING,
        Mxfp4MoeBackend.CPU,
        Mxfp4MoeBackend.EMULATION,
    ]
    if current_platform.is_cuda() and (
        current_platform.is_device_capability_family(110)
        or current_platform.is_device_capability_family(120)
    ):
        # Keep TRITON as an opt-in. Consumer Blackwell: the OAI Triton kernels
        # run but their 99KB shared memory budget caps them at small tiles, so
        # MARLIN prefills ~10% faster at equal decode throughput. Jetson Thor
        # (SM110): MARLIN stays the default as it has not been benchmarked.
        _AVAILABLE_BACKENDS.remove(Mxfp4MoeBackend.TRITON)
        _AVAILABLE_BACKENDS.insert(
            _AVAILABLE_BACKENDS.index(Mxfp4MoeBackend.BATCHED_MARLIN) + 1,
            Mxfp4MoeBackend.TRITON,
        )
    return prioritize_humming(_AVAILABLE_BACKENDS)


def _get_priority_backends() -> list[Mxfp4MoeBackend]:
    """Get available backends in priority order. SM100+ prefers DeepGEMM FP4 /
    TRTLLM MXFP8; SM90 falls through to Humming or Marlin (the
    backend-level `is_supported_config` check filters by device capability).
    """
    if current_platform.is_rocm():
        return [
            Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
            Mxfp4MoeBackend.AITER_MXFP4_BF16,
            Mxfp4MoeBackend.EMULATION,
        ]
    if current_platform.is_xpu():
        return [Mxfp4MoeBackend.XPU]
    if current_platform.is_cpu():
        return [Mxfp4MoeBackend.CPU]
    _AVAILABLE_BACKENDS = [
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.DEEPGEMM_MXFP4,
        # TRITON_UNFUSED has bug with MTP support
        # TODO re-enable after kernel is fixed
        # TRITON_UNFUSED
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
        Mxfp4MoeBackend.HUMMING,
    ]
    return prioritize_humming(_AVAILABLE_BACKENDS)


def _backend_activation_key(backend: Mxfp4MoeBackend) -> QuantKey | None:
    """Map backend to the activation key used for selection."""
    if backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        return kFp8Dynamic128Sym
    if backend == Mxfp4MoeBackend.B12X_MXFP4_MXFP8:
        return kMxfp8Dynamic
    if backend in (
        Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
        Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_MXFP8,
    ):
        return kMxfp8Dynamic
    if backend == Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8:
        return kMxfp8DynamicMixed
    if backend == Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4:
        return kMxfp4DynamicMixed
    if backend in (
        Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    ):
        return kMxfp8Dynamic
    if backend == Mxfp4MoeBackend.AITER_MXFP4_FP8:
        return kFp8StaticTensorSym
    if backend in (
        Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
        Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
        Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_MXFP4,
    ):
        return kMxfp4Dynamic
    if backend == Mxfp4MoeBackend.XPU and current_platform.is_xpu():
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExpertsMxFp4

        return XPUExpertsMxFp4.activation_key()
    return None  # BF16 activation


def aiter_situv2_activation_key() -> QuantKey | None:
    """Ask AITER which dtype its SiTUv2 dispatch will use on this device."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import resolve_activation_dtype

    from vllm.platforms.rocm import on_gfx1250

    dtype = resolve_activation_dtype(
        QuantType.per_1x32,
        dtypes.fp4x2,
        activation=ActivationType.Situv2,
        gfx="gfx1250" if on_gfx1250() else None,
    )
    return {dtypes.bf16: None, dtypes.fp4x2: kMxfp4Dynamic, dtypes.fp8: kMxfp8Dynamic}[
        dtype
    ]


def _user_moe_activation_override() -> QuantKey | None:
    """User's MoE activation override from quantization_config, or None."""
    return user_activation_override("moe", get_current_vllm_config_or_none())[0]


def _user_moe_activation_override_is_set() -> bool:
    """Whether the user set the MoE activation, explicit `null` included."""
    return user_activation_override("moe", get_current_vllm_config_or_none())[1]


def _resolve_activation_key(
    model_activation_key: QuantKey | None,
) -> QuantKey | None:
    """Apply `--quantization-config.moe.activation` to the checkpoint's
    activation key. An explicit override wins, `null` included (BF16)."""
    user_override = _user_moe_activation_override()
    if user_override is None and not _user_moe_activation_override_is_set():
        return model_activation_key
    if model_activation_key is not None and model_activation_key != user_override:
        logger.warning_once(
            "Overriding the checkpoint MoE activation=%s with "
            "quantization_config.moe.activation=%s.",
            model_activation_key,
            user_override,
        )
    return user_override


def resolve_default_moe_activation_key(
    default_activation_key: QuantKey | None,
) -> QuantKey | None:
    """Combine an activation key the model only defaults to with the user
    override, which takes precedence (`null` included, BF16). Unlike
    `_resolve_activation_key`, a disagreement is not a conflict: nothing in the
    checkpoint depends on the default."""
    if not _user_moe_activation_override_is_set():
        return default_activation_key
    return _user_moe_activation_override()


def _aiter_deferred_activation_key(
    backend: Mxfp4MoeBackend, config: FusedMoEConfig, activation_key: QuantKey | None
) -> QuantKey | None:
    """Resolve the MXFP8 activation quantization MoRI EPv1 runs before dispatch.

    Only the interleaved (non-SiTU, non-a4w4) path can defer to MoRI, on the fixed
    MXFP8 backend. Fixed BF16 and the mixed policies cannot defer; raise
    for an explicit request the selected policy cannot run.
    """
    user_requested = _user_moe_activation_override_is_set()
    if activation_key is None and not user_requested:
        return None

    if (
        config.activation == MoEActivation.SITU
        and backend not in AITER_FLYDSL_MXFP4_BACKENDS
    ):
        computed_key = aiter_situv2_activation_key()
    elif config.use_mxfp4_w4a4_dsv4:
        computed_key = kMxfp4Dynamic
    elif (
        activation_key == kMxfp8Dynamic
        and backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP8
        and config.use_mori_epv1_kernels
    ):
        return kMxfp8Dynamic
    else:
        computed_key = _backend_activation_key(backend)

    if activation_key != computed_key and user_requested:
        requested = "null (BF16)" if activation_key is None else activation_key
        computed = "null (BF16)" if computed_key is None else computed_key
        raise ValueError(
            f"quantization_config.moe.activation={requested} cannot run on "
            f"{backend.value} experts in this "
            f"configuration, which compute with activation={computed}."
        )
    return None


def _humming_lacks_activation(
    activation_key: QuantKey | None, activation_override_is_set: bool
) -> bool:
    """MXFP4 activations need SM100. Hopper's WGMMA kernels need FP32 input
    scales, so they run only a checkpoint's MXFP8, as block FP8."""
    if envs.VLLM_HUMMING_INPUT_QUANT_CONFIG:
        return False
    if activation_key == kMxfp4Dynamic:
        return not current_platform.has_device_capability(100)
    return (
        activation_key == kMxfp8Dynamic
        and activation_override_is_set
        and current_platform.is_device_capability_family(90)
    )


def _resolve_humming_activation_key(
    activation_key: QuantKey | None,
    *,
    activation_override_is_set: bool,
) -> QuantKey | None:
    """Resolve Humming's default activation format before weight conversion."""
    if _humming_lacks_activation(activation_key, activation_override_is_set):
        if activation_override_is_set or envs.VLLM_STRICT_QUANT_SCHEME:
            raise ValueError(
                f"moe_backend='humming' does not support activation={activation_key} "
                f"on {current_platform.device_name}."
            )
        _log_bf16_fallback(Mxfp4MoeBackend.HUMMING, kMxfp4Dynamic)
        return None
    if (
        activation_key == kMxfp8Dynamic
        and not activation_override_is_set
        and not envs.VLLM_HUMMING_INPUT_QUANT_CONFIG
        and current_platform.is_device_capability_family(90)
    ):
        logger.info_once(
            "Running checkpoint MXFP8 MoE activations as block FP8 "
            "(group 128) on Hopper."
        )
        return kFp8Dynamic128Sym
    return activation_key


def _humming_input_schema(
    activation_key: QuantKey | None,
) -> "BaseInputSchema | None":
    """Humming input schema for an already-resolved activation key."""
    if activation_key is None or envs.VLLM_HUMMING_INPUT_QUANT_CONFIG:
        return None
    from vllm.model_executor.layers.quantization.utils.humming import (
        quant_key_to_input_schema,
    )

    return quant_key_to_input_schema(activation_key)


def _applies_requested_activation(
    backend: Mxfp4MoeBackend, requested_activation_key: QuantKey | None
) -> bool:
    """Whether `backend` quantizes activations to the requested key itself
    rather than to a key of its own."""
    # Humming quantizes activations itself to the user's override.
    return backend == Mxfp4MoeBackend.EMULATION or (
        backend == Mxfp4MoeBackend.HUMMING
        and requested_activation_key == _user_moe_activation_override()
    )


def _warn_on_bf16_fallback(
    backend: Mxfp4MoeBackend, requested_activation_key: QuantKey | None
) -> None:
    if (
        requested_activation_key is not None
        and backend != Mxfp4MoeBackend.HUMMING
        and not _applies_requested_activation(backend, requested_activation_key)
        and _backend_activation_key(backend) is None
    ):
        _log_bf16_fallback(backend, requested_activation_key)


def _log_bf16_fallback(backend: Mxfp4MoeBackend, requested_key: QuantKey) -> None:
    logger.warning_once(
        "Requested MXFP4 MoE activation=%s. Falling back to '%s' with BF16 "
        "activations. Set "
        "VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback.",
        requested_key,
        backend.value,
    )


def _warn_on_humming_bf16_fallback(
    layer: torch.nn.Module, requested_key: QuantKey | None
) -> None:
    if requested_key is None:
        return

    from vllm.utils.humming import InputQuantizationMode

    if all(
        schema.a_dtype is None
        or schema.a_dtype.num_bits == 16
        or schema.input_quant_mode == InputQuantizationMode.Disabled
        for schema in layer.input_schemas.values()
    ):
        logger.warning_once(
            "Humming is using unquantized activations for MXFP4 MoE "
            "(requested activation=%s).",
            requested_key,
        )


class Mxfp4MoEKernelOracle(MoEKernelOracle[Mxfp4MoeBackend]):
    """MXFP4 MoE backend selection for one deployment configuration."""

    name = "Mxfp4"
    placeholder_backend = Mxfp4MoeBackend.NONE

    def backend_to_kernel_cls(
        self, backend: Mxfp4MoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)


def _requested_kernel_cls(
    backend: Mxfp4MoeBackend,
    config: FusedMoEConfig,
) -> list[type[mk.FusedMoEExperts]]:
    """Kernel classes for an explicitly requested backend. The LoRA-aware
    TRT-LLM experts are opt-in: "auto" keeps its current LoRA selection."""
    candidates = backend_to_kernel_cls(backend)
    if not config.is_lora_enabled or backend not in TRTLLM_BACKENDS:
        return candidates
    if backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8:
        raise ValueError(
            Mxfp4MoEKernelOracle(config, kMxfp4Static).make_log_unsupported(
                backend,
                "expert LoRA is not supported with MXFP8 activations; use "
                "moe_backend='flashinfer_trtllm'",
            )
        )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
        TrtLlmMxfp4LoRAExperts,
    )

    return [TrtLlmMxfp4LoRAExperts, *candidates]


def _filter_by_activation(
    backends: list[Mxfp4MoeBackend],
    requested_activation_key: QuantKey | None,
    config: FusedMoEConfig,
    explicit_null: bool = False,
) -> list[Mxfp4MoeBackend]:
    """Pick variants matching `requested_activation_key`, followed by BF16
    variants as a higher-precision fallback unless VLLM_STRICT_QUANT_SCHEME
    forbids it. `explicit_null` is a user request for BF16 activations
    (`activation: null`) and rules out quantized-only backends; without a
    request the model's default AITER policy comes first (mixed BF16/MXFP8 for
    gpt-oss, MXFP8 otherwise)."""
    override_is_set = _user_moe_activation_override_is_set()
    if (
        Mxfp4MoeBackend.HUMMING in backends
        and (envs.VLLM_STRICT_QUANT_SCHEME or override_is_set)
        and _humming_lacks_activation(requested_activation_key, override_is_set)
    ):
        backends = [b for b in backends if b != Mxfp4MoeBackend.HUMMING]
    if (
        config.activation == MoEActivation.SITU
        and (
            any(b in AITER_SITUV2_BACKENDS for b in backends)
            # A single FlyDSL backend pins its own dtype; AITER's policy only
            # chooses between them.
            or all(b in backends for b in AITER_FLYDSL_MXFP4_BACKENDS)
        )
        and not override_is_set
    ):
        from vllm._aiter_ops import rocm_aiter_ops

        if rocm_aiter_ops.is_fused_moe_enabled():
            requested_activation_key = aiter_situv2_activation_key()

    bf16 = [b for b in backends if _backend_activation_key(b) is None]

    if requested_activation_key is not None:
        # Preserve the legacy separated SwiGLU policy for a model's W4A4
        # default, but honor an explicit MXFP4 activation override at every M.
        use_mixed_mxfp4 = (
            requested_activation_key == kMxfp4Dynamic
            and config.activation
            in (MoEActivation.SWIGLUOAI, MoEActivation.SWIGLUOAI_UNINTERLEAVE)
            and not override_is_set
        )
        matching = [
            b
            for b in backends
            if _backend_activation_key(b) == requested_activation_key
            or b == Mxfp4MoeBackend.EMULATION
            or (use_mixed_mxfp4 and b == Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4)
        ]
        if envs.VLLM_STRICT_QUANT_SCHEME:
            bf16 = [
                b
                for b in bf16
                if _applies_requested_activation(b, requested_activation_key)
            ]
        return matching + [b for b in bf16 if b not in matching]
    if explicit_null:
        return bf16
    # No request: the model's default AITER policy first, then the BF16 variants.
    if current_platform.is_rocm():
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterMxfp4Experts,
        )

        if not AiterMxfp4Experts._uses_fixed_mxfp8(config):
            # gpt-oss keeps AITER's token count; SiTUv2 can select fixed BF16.
            preferred = (
                Mxfp4MoeBackend.AITER_MXFP4_BF16
                if config.activation == MoEActivation.SITU
                else Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8
            )
        else:
            preferred = Mxfp4MoeBackend.AITER_MXFP4_MXFP8
        return [b for b in [preferred] if b in backends] + [
            b for b in (bf16 if bf16 else backends) if b != preferred
        ]
    return bf16 if bf16 else backends


def _get_requested_backends(
    runner_backend: MoEBackend,
    requested_activation_key: QuantKey | None,
    config: FusedMoEConfig,
    explicit_null: bool = False,
) -> list[Mxfp4MoeBackend]:
    backends = map_mxfp4_backend(runner_backend)
    if runner_backend == "b12x":
        if envs.VLLM_B12X_MOE_FP4_FORCE_A16:
            backends = [Mxfp4MoeBackend.B12X_MXFP4_BF16]
        # An explicit override, including BF16, must pass the activation filter.
        if _user_moe_activation_override_is_set():
            return _filter_by_activation(
                backends, requested_activation_key, config, explicit_null
            )
        # With no requested activation, keep b12x's backend order.
        if requested_activation_key is None:
            return backends
        # Outside strict mode, b12x can choose its precision for MXFP4 checkpoints.
        if (
            requested_activation_key == kMxfp4Dynamic
            and not envs.VLLM_STRICT_QUANT_SCHEME
        ):
            return backends
    return _filter_by_activation(
        backends, requested_activation_key, config, explicit_null
    )


def select_mxfp4_moe_backend(
    config: FusedMoEConfig,
    activation_key: QuantKey | None = None,
    *,
    prefer_native_bf16: bool = False,
) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts]]:
    """Select the primary MXFP4 MoE backend.

    Args:
        config: MoE configuration
        activation_key: Optional activation quantization key declared by
            the checkpoint. Backends that match it are preferred, with BF16
            activation backends as a fallback.
            Use kFp8StaticTensorSym for W4A8 scheme.
        prefer_native_bf16: Try native BF16 kernels before emulation for
            checkpoint-default MXFP4 activations in non-strict auto selection.

    Note: Shape-specific fallbacks may still occur at runtime.
    Returns `NONE` and a placeholder experts class for requantization sources.

    """
    # TODO: migrate to oracle base method.
    source = Mxfp4MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    runner_backend = config.moe_backend
    requested_activation_key = _resolve_activation_key(activation_key)

    # TODO: Remove config.use_mxfp4_w4a4_dsv4.
    if config.use_mxfp4_w4a4_dsv4:
        # The opt-in requires AITER's separated layout with fixed MXFP4
        # compute. The checkpoint's default activation does not select it.
        backend = Mxfp4MoeBackend.AITER_MXFP4_MXFP4
        from vllm.platforms.rocm import on_gfx1250

        if on_gfx1250():
            raise ValueError(
                "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 is gfx950-only: AITER on "
                "gfx1250 has no separated gate/up MXFP4 MoE kernel. Unset it."
            )
        if runner_backend not in ("auto", "aiter", "aiter_mxfp4_mxfp4"):
            raise ValueError(
                f"VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 requires {backend.value}, "
                f"not moe_backend={runner_backend!r}."
            )
        _aiter_deferred_activation_key(backend, config, requested_activation_key)
        oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, kMxfp4Dynamic)
        return oracle.return_or_raise(backend)

    activation_format = config.activation_format

    explicit_null = requested_activation_key is None and (
        _user_moe_activation_override_is_set()
    )
    if runner_backend != "auto":
        requested_backends = _get_requested_backends(
            runner_backend, requested_activation_key, config, explicit_null
        )
        if activation_format.is_batched:
            requested_backends = [
                Mxfp4MoeBackend.BATCHED_MARLIN if b == Mxfp4MoeBackend.MARLIN else b
                for b in requested_backends
            ]
        if not requested_backends:
            strict = (
                " (VLLM_STRICT_QUANT_SCHEME=1 forbids running it with BF16 activations)"
                if envs.VLLM_STRICT_QUANT_SCHEME
                else ""
            )
            raise ValueError(
                f"moe_backend={runner_backend!r} does not support "
                f"activation={requested_activation_key or 'null (BF16)'}{strict}"
            )
        oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, requested_activation_key)
        last_error: Exception | None = None
        for requested_backend in requested_backends:
            act_key = (
                requested_activation_key
                if requested_backend == Mxfp4MoeBackend.EMULATION
                else _backend_activation_key(requested_backend)
            )
            try:
                selected = oracle.return_or_raise(
                    requested_backend,
                    kernel_classes=_requested_kernel_cls(requested_backend, config),
                    activation_key=act_key,
                )
            except ValueError as e:
                last_error = e
            else:
                _warn_on_bf16_fallback(requested_backend, requested_activation_key)
                return selected
        assert last_error is not None
        raise last_error

    # Select kernels in order of backend.
    AVAILABLE_BACKENDS = _filter_by_activation(
        _get_priority_backends_for_gpt_oss(),
        requested_activation_key,
        config,
        explicit_null,
    )
    if (
        prefer_native_bf16
        and requested_activation_key == kMxfp4Dynamic
        and not envs.VLLM_STRICT_QUANT_SCHEME
        and not _user_moe_activation_override_is_set()
    ):
        AVAILABLE_BACKENDS.sort(
            key=lambda backend: backend == Mxfp4MoeBackend.EMULATION
        )

    unsupported_reasons: list[tuple[Mxfp4MoeBackend, str | None]] = []
    oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, requested_activation_key)
    for backend in AVAILABLE_BACKENDS:
        # EMULATION takes the requested key, other backends use their own
        act_key = (
            requested_activation_key
            if backend == Mxfp4MoeBackend.EMULATION
            else _backend_activation_key(backend)
        )
        kernel_cls, rejected = oracle.try_backend(backend, activation_key=act_key)
        if kernel_cls is not None:
            logger.debug_once(oracle.make_log_backend(backend))
            _warn_on_bf16_fallback(backend, requested_activation_key)
            return backend, kernel_cls
        unsupported_reasons.extend((backend, reason) for _, reason in rejected)

    unsupported_log = "; ".join(
        [
            f"backend: {backend.value}, reason: {reason}"
            for backend, reason in unsupported_reasons
        ]
    )
    raise NotImplementedError(
        "No MXFP4 MoE backend supports the deployment configuration. "
        f"weight_key=kMxfp4Static, activation_key={activation_key}. "
        f"Candidate backends were: "
        f"{[backend.value for backend in AVAILABLE_BACKENDS]}. "
        f"Unsupported reasons: {unsupported_log}. "
    )


def select_deepseek_v4_mxfp4_moe_backend(
    config: FusedMoEConfig,
) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts] | None]:
    """Select the MXFP4 MoE backend with MXFP8 activation as top priority.
    Falls back through BF16 and other backends.
    Returns `NONE` and a placeholder experts class for requantization sources.
    """
    # TODO: migrate to oracle base method.
    source = Mxfp4MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    if config.use_mxfp4_w4a4_dsv4 or (
        config.activation == MoEActivation.SITU and current_platform.is_rocm()
    ):
        return select_mxfp4_moe_backend(
            config, activation_key=config.qat_activation_key
        )

    activation_format = config.activation_format
    # An explicit --quantization-config.moe.activation (`null` included) wins
    # over the checkpoint's QAT activation.
    user_requested = _user_moe_activation_override_is_set()
    requested_activation_key = _resolve_activation_key(config.qat_activation_key)
    explicit_null = requested_activation_key is None and user_requested

    # Honor explicit moe_backend (e.g. "marlin", "triton_unfused") before
    # falling back to the auto priority list.
    runner_backend = config.moe_backend
    if runner_backend != "auto":
        if runner_backend == "b12x":
            requested_backends = _get_requested_backends(runner_backend, None, config)
        else:
            # Try every variant of the alias in priority order. Narrowing to
            # the BF16 variant would drop SM100+ W4A8 variants on devices where
            # the BF16 variant is gated to SM90.
            requested_backends = map_mxfp4_backend(runner_backend)
            if requested_activation_key is not None or explicit_null:
                requested_backends = _filter_by_activation(
                    requested_backends,
                    requested_activation_key,
                    config,
                    explicit_null,
                )
        if activation_format.is_batched:
            requested_backends = [
                Mxfp4MoeBackend.BATCHED_MARLIN if b == Mxfp4MoeBackend.MARLIN else b
                for b in requested_backends
            ]
        last_error: Exception | None = None
        oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, None)
        for requested_backend in requested_backends:
            try:
                return oracle.return_or_raise(
                    requested_backend,
                    kernel_classes=_requested_kernel_cls(requested_backend, config),
                    activation_key=_backend_activation_key(requested_backend),
                )
            except ValueError as e:
                last_error = e
        assert last_error is not None
        raise last_error

    # DeepSeek-V4 on ROCm: prefer AITER FlyDSL MoE (better perf + accuracy
    # after shuffle/TP-offset fixes), with Triton-unfused as fallback.
    if (
        current_platform.is_rocm()
        and config.routing_method == RoutingMethodType.DeepseekV4
    ):
        priority_backends = [
            Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
            Mxfp4MoeBackend.AITER_MXFP4_BF16,
            Mxfp4MoeBackend.TRITON_UNFUSED,
        ]
    else:
        priority_backends = _get_priority_backends()
    if user_requested:
        priority_backends = _filter_by_activation(
            priority_backends, requested_activation_key, config, explicit_null
        )

    # Iterate priority backends: TRTLLM MXFP8, then Triton.
    oracle = Mxfp4MoEKernelOracle(config, kMxfp4Static, None)
    for backend in priority_backends:
        kernel_cls, _ = oracle.try_backend(
            backend, activation_key=_backend_activation_key(backend)
        )
        if kernel_cls is not None:
            logger.debug_once(oracle.make_log_backend(backend))
            return backend, kernel_cls

    raise NotImplementedError(
        "No MXFP4 MoE backend supports the deployment configuration."
    )


def mxfp4_round_up_hidden_size_and_intermediate_size(
    backend: Mxfp4MoeBackend,
    hidden_size: int,
    intermediate_size: int,
    activation: MoEActivation | None = None,
    use_separated_a4w4: bool = False,
) -> tuple[int, int]:
    """Round up hidden_size and intermediate_size based on backend requirements."""
    if backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        # The megakernel takes the model's dimensions and validates them itself.
        return hidden_size, intermediate_size
    if backend in B12X_BACKENDS:
        # b12x plans for the exact model dimensions. B12xExperts validates the
        # required MXFP4 block alignment before selecting the backend.
        return hidden_size, intermediate_size
    if backend == Mxfp4MoeBackend.EMULATION:
        # Emulation has no kernel tile; it only needs OCP MX block alignment so the
        # per-block scale buffers (`dim // OCP_MX_BLOCK_SIZE`) aren't floor-truncated
        # by a non-block-aligned TP/DP shard (e.g. 2880 // 4 = 720).
        intermediate_size = round_up(intermediate_size, OCP_MX_BLOCK_SIZE)
        hidden_size = round_up(hidden_size, OCP_MX_BLOCK_SIZE)
    elif backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        # DeepGEMM requires M/N/K alignment
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 128)
    elif backend == Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4:
        # CUTLASS scale tiles cover 128 rows by 128 elements
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 128)
    elif backend in (Mxfp4MoeBackend.MARLIN, Mxfp4MoeBackend.BATCHED_MARLIN):
        intermediate_size = round_up(intermediate_size, 128)
        if current_platform.is_xpu():
            hidden_size = round_up(hidden_size, 128)
        else:
            hidden_size = round_up(hidden_size, 256)
    elif backend in TRTLLM_BACKENDS:
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 256)
    elif backend in (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    ):
        intermediate_size = round_up(intermediate_size, 128)
        hidden_size = round_up(hidden_size, 128)
    elif current_platform.is_rocm():
        from vllm.platforms.rocm import get_cdna_version

        is_situ_or_silu = activation in (
            MoEActivation.SITU,
            MoEActivation.SILU,
        )

        # K3's AITER A16W4 SiTU kernel handles K3's native intermediate size
        # (moe_intermediate 3072; e.g. 384/partition at TP8). Align to 128
        # rather than the generic ROCm 256 round-up, which would inflate
        # weights and OOM.
        aiter_internal_quant = _aiter_mxfp4_internal_activation_quant(
            backend, activation, use_separated_a4w4
        )
        aiter_uses_128 = aiter_internal_quant or backend in AITER_FLYDSL_MXFP4_BACKENDS

        # matmul_ogs uses block_k=128 for MXFP4 on pre-CDNA4 GPUs.
        # CDNA4's F16xMXFP4 configuration uses block_k=256.
        triton_uses_128 = (
            backend == Mxfp4MoeBackend.TRITON_UNFUSED and get_cdna_version() != 4
        )
        aiter_w4a4 = (
            backend in AITER_SEPARATED_MXFP4_BACKENDS and not aiter_internal_quant
        )

        intermediate_alignment = (
            128
            if aiter_w4a4 or (is_situ_or_silu and (aiter_uses_128 or triton_uses_128))
            else 256
        )
        # W4A4 stage 1 still requires a 256-aligned hidden dimension.
        hidden_alignment = 256 if aiter_w4a4 else intermediate_alignment

        intermediate_size = round_up(intermediate_size, intermediate_alignment)
        hidden_size = round_up(hidden_size, hidden_alignment)
    elif backend == Mxfp4MoeBackend.CPU:
        # CPU AMX kernel uses BLOCK_N=32, align to 32
        intermediate_size = round_up(intermediate_size, 32)
        hidden_size = round_up(hidden_size, 32)
    else:
        intermediate_size = round_up(intermediate_size, 64)
    return hidden_size, intermediate_size


def _interleave_gate_up_rows(t: torch.Tensor) -> torch.Tensor:
    """Interleave the gate/up rows of weights, scales, or bias along dim 1."""
    assert t.size(1) % 2 == 0, f"expected an even gate/up row count, got {t.size(1)}"
    gate, up = t.chunk(2, dim=1)
    return torch.stack((gate, up), dim=2).flatten(1, 2)


def convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
    mxfp4_backend: Mxfp4MoeBackend,
    layer: torch.nn.Module,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    w13_input_scale: torch.Tensor | None = None,
    w2_input_scale: torch.Tensor | None = None,
    _cache_permute_indices: dict[torch.Size, torch.Tensor] | None = None,
    activation: MoEActivation | None = None,
    activation_quant_key: QuantKey | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    Union[torch.Tensor, "PrecisionConfig"],
    Union[torch.Tensor, "PrecisionConfig"],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Convert loaded weights into backend-specific kernel format."""
    if mxfp4_backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        w13_weight_scale, w2_weight_scale = _pack_deepgemm_mxfp4_scales(
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
        )

        return (
            w13_weight.data,
            w2_weight.data,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    num_experts = w13_weight.shape[0]
    intermediate_size = w13_weight.shape[1] // 2
    hidden_size = w13_weight.shape[2] * 2

    sf_block_size = 32  # mxfp4 block size

    if mxfp4_backend == Mxfp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
        )

        convert_to_humming_moe_kernel_format(
            layer,
            quant_config={"quant_method": "gpt_oss_mxfp4"},
            input_schema=_humming_input_schema(activation_quant_key),
            allow_input_schema_fallback=False,
        )
        _warn_on_humming_bf16_fallback(layer, activation_quant_key)
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            getattr(layer, "w13_bias", None),
            getattr(layer, "w2_bias", None),
        )
    elif mxfp4_backend in (
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
    ):
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        return prepare_moe_mxfp4_layer_for_marlin(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend in TRTLLM_BACKENDS:
        assert _cache_permute_indices is not None
        from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
        from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

        # gemm1_alpha/beta/clamp_limit are created by the expert class
        # (TrtLlmMxfp4ExpertsBase), not on the layer.

        w13_weight = w13_weight.data
        w2_weight = w2_weight.data
        w13_weight_scale = w13_weight_scale.data
        w2_weight_scale = w2_weight_scale.data
        assert w13_bias is not None and w2_bias is not None
        w13_bias = w13_bias.data.to(torch.float32)
        w2_bias = w2_bias.data.to(torch.float32)

        # Swap w1 and w3 as the definition of swiglu is different in trtllm-gen
        def swap_every_two_rows(x, axis=-1):
            shape = x.shape
            if axis < 0:
                axis = len(shape) + axis
            new_shape = list(shape)
            new_shape[axis] = shape[axis] // 2
            new_shape.insert(axis + 1, 2)
            x = x.reshape(*new_shape)
            x = x.flip(axis + 1)
            new_shape = list(shape)
            return x.reshape(*new_shape)

        w13_weight_scale = swap_every_two_rows(w13_weight_scale, -2)
        w13_weight = swap_every_two_rows(w13_weight, -2)
        w13_bias = swap_every_two_rows(w13_bias, -1)

        # Shuffle weights and scaling factors for transposed mma output
        gemm1_weights_shuffled = []
        gemm1_scales_shuffled = []
        gemm2_weights_shuffled = []
        gemm2_scales_shuffled = []
        gemm1_bias_shuffled = []
        gemm2_bias_shuffled = []
        epilogue_tile_m = 128
        for i in range(num_experts):
            # w13 weight
            permute_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_weight[i].view(torch.uint8),
                epilogue_tile_m,
            )
            gemm1_weights_shuffled.append(
                w13_weight[i]
                .view(torch.uint8)[permute_indices.to(w13_weight.device)]
                .contiguous()
            )
            # w13 scale
            permute_sf_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_weight_scale[i].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
            )
            gemm1_scales_shuffled.append(
                nvfp4_block_scale_interleave(
                    w13_weight_scale[i]
                    .view(torch.uint8)[permute_sf_indices.to(w13_weight_scale.device)]
                    .contiguous()
                )
            )
            # w13 bias
            permute_bias_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_bias[i].clone().reshape(-1, 1),
                epilogue_tile_m,
            )
            gemm1_bias_shuffled.append(
                w13_bias[i]
                .clone()
                .reshape(-1, 1)[permute_bias_indices.to(w13_bias.device)]
                .contiguous()
            )
            # w2 weight
            permute_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_weight[i].view(torch.uint8),
                epilogue_tile_m,
            )
            gemm2_weights_shuffled.append(
                w2_weight[i]
                .view(torch.uint8)[permute_indices.to(w2_weight.device)]
                .contiguous()
            )
            # w2 scale
            permute_sf_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_weight_scale[i].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
            )
            gemm2_scales_shuffled.append(
                nvfp4_block_scale_interleave(
                    w2_weight_scale[i]
                    .view(torch.uint8)[permute_sf_indices.to(w2_weight_scale.device)]
                    .contiguous()
                )
            )
            # w2 bias
            permute_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_bias[i].clone().reshape(-1, 1),
                epilogue_tile_m,
            )
            gemm2_bias_shuffled.append(
                w2_bias[i]
                .clone()
                .reshape(-1, 1)[permute_indices.to(w2_bias.device)]
                .contiguous()
            )

        w13_weight = torch.stack(gemm1_weights_shuffled)
        w13_weight_scale = (
            torch.stack(gemm1_scales_shuffled)
            .reshape(num_experts, 2 * intermediate_size, hidden_size // sf_block_size)
            .view(torch.float8_e4m3fn)
        )
        w2_weight = torch.stack(gemm2_weights_shuffled)
        w2_weight_scale = (
            torch.stack(gemm2_scales_shuffled)
            .reshape(num_experts, hidden_size, intermediate_size // sf_block_size)
            .view(torch.float8_e4m3fn)
        )
        w13_bias = torch.stack(gemm1_bias_shuffled).reshape(num_experts, -1)
        w2_bias = torch.stack(gemm2_bias_shuffled).reshape(num_experts, -1)

        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend in (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    ):
        # De-interleave and swap for w13 weight, bias, and scales
        w13_w = w13_weight.data
        gate_w, up_w = w13_w[:, ::2, :], w13_w[:, 1::2, :]
        deinterleaved_w13_w = torch.cat([gate_w, up_w], dim=1)
        w1_w, w3_w = torch.chunk(deinterleaved_w13_w, 2, dim=1)
        w13_weight_swapped = torch.cat([w3_w, w1_w], dim=1)

        assert w13_bias is not None and w2_bias is not None
        w13_b = w13_bias.data.to(torch.float32)
        gate_b, up_b = w13_b[:, ::2], w13_b[:, 1::2]
        deinterleaved_w13_b = torch.cat([gate_b, up_b], dim=1)
        b1, b3 = torch.chunk(deinterleaved_w13_b, 2, dim=-1)
        w13_bias_swapped = torch.cat([b3, b1], dim=-1).to(torch.bfloat16)

        w13_s = w13_weight_scale.data
        gate_s, up_s = w13_s[:, ::2, :], w13_s[:, 1::2, :]
        deinterleaved_w13_s = torch.cat([gate_s, up_s], dim=1)
        s1, s3 = torch.chunk(deinterleaved_w13_s, 2, dim=1)
        w13_scale_swapped = torch.cat([s3, s1], dim=1)

        if mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8:
            from flashinfer import block_scale_interleave

            orig_shape = w13_scale_swapped.shape
            w13_scale_interleaved = block_scale_interleave(
                w13_scale_swapped.view(torch.uint8)
            ).reshape(orig_shape)

            w2_s = w2_weight_scale.data
            orig_shape = w2_s.shape
            w2_scale_interleaved = block_scale_interleave(
                w2_s.view(torch.uint8)
            ).reshape(orig_shape)

            return (
                w13_weight_swapped,
                w2_weight,
                w13_scale_interleaved,
                w2_scale_interleaved,
                w13_bias_swapped,
                w2_bias,
            )

        else:
            assert mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16

            from flashinfer.fused_moe import (
                interleave_moe_scales_for_sm90_mixed_gemm,
                interleave_moe_weights_for_sm90_mixed_gemm,
            )

            w13_weight_interleaved = interleave_moe_weights_for_sm90_mixed_gemm(
                w13_weight_swapped.contiguous(), "fp4"
            )
            w2_weight_interleaved = interleave_moe_weights_for_sm90_mixed_gemm(
                w2_weight.contiguous(), "fp4"
            )
            w31_scales_interleaved = interleave_moe_scales_for_sm90_mixed_gemm(
                w13_scale_swapped.to(torch.uint8)
            )
            w2_scale_interleaved = interleave_moe_scales_for_sm90_mixed_gemm(
                w2_weight_scale.data.to(torch.uint8)
            )

            return (
                w13_weight_interleaved,
                w2_weight_interleaved,
                w31_scales_interleaved,
                w2_scale_interleaved,
                w13_bias_swapped,
                w2_bias,
            )

    elif mxfp4_backend == Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4:
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        # Triton moe_gemm_a4w4: uint8 column-major weights.
        w13_data = w13_weight.data.view(torch.uint8)
        w2_data = w2_weight.data.view(torch.uint8)
        w13_scale_data = w13_weight_scale.data.view(torch.uint8)

        # The fused swiglu epilogue (SWIGLUOAI and SILU) reads gate/up
        # interleaved along N.
        if getattr(layer, "activation", None) in (
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.SILU,
        ):
            w13_data = _interleave_gate_up_rows(w13_data)
            w13_scale_data = _interleave_gate_up_rows(w13_scale_data)

        # Transpose to [E, K, N] — the view has stride(-2)==1 (column-major),
        # which is what moe_gemm_a4w4 asserts.
        w13_data = w13_data.transpose(1, 2)
        w2_data = w2_data.transpose(1, 2)

        # Scales are [E, N, K_scale]; both kernels index them as
        # [E, K_scale, N] with K innermost, so transpose(1, 2)
        # Keep them uint8: Triton moe_gemm_a4w4 takes e8m0 scales
        w13_scale = w13_scale_data.transpose(1, 2)
        w2_scale = w2_weight_scale.data.view(torch.uint8).transpose(1, 2)

        from aiter.ops.triton.utils.shuffle import shuffle_scale_moe

        w13_scale = shuffle_scale_moe(
            w13_scale,
            arch="gfx1250",
            preshuffle_factor=32,
            scale_kwidth=4,
        )
        w2_scale = shuffle_scale_moe(
            w2_scale,
            arch="gfx1250",
            preshuffle_factor=32,
            scale_kwidth=4,
        )

        return (w13_data, w2_data, w13_scale, w2_scale, w13_bias, w2_bias)

    elif mxfp4_backend in AITER_SEPARATED_MXFP4_BACKENDS:
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        # e8m0_shuffle on weight scales (GFX950 swizzle layout)
        from aiter.utility.fp4_utils import e8m0_shuffle

        from vllm._aiter_ops import rocm_aiter_ops

        # New tensors, not `.data` rebinds: `_setup_kernel` writes them into
        # the params' storage, which captured CUDA graphs read across reloads.
        s0, s1, _ = w13_weight_scale.shape
        w13_weight_scale = e8m0_shuffle(w13_weight_scale.view(s0 * s1, -1)).view(
            s0, s1, -1
        )

        s0, s1, _ = w2_weight_scale.shape
        w2_weight_scale = e8m0_shuffle(w2_weight_scale.view(s0 * s1, -1)).view(
            s0, s1, -1
        )

        # View as native FP4 dtype
        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        if fp4_dtype is not None:
            w13_weight.data = w13_weight.data.view(fp4_dtype)
            w2_weight.data = w2_weight.data.view(fp4_dtype)

        # Shuffle weights for AITER CK kernel
        shuffled_w13, shuffled_w2 = rocm_aiter_ops.shuffle_weights(
            w13_weight, w2_weight
        )
        shuffled_w13.is_shuffled = True
        shuffled_w2.is_shuffled = True

        return (
            shuffled_w13,
            shuffled_w2,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend in AITER_INTERLEAVED_MXFP4_BACKENDS:
        from vllm._aiter_ops import rocm_aiter_ops

        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        e, n, k = w13_weight.shape

        # De-interleave w13 rows: gate/up pairs -> contiguous gate, up blocks
        w13_weight.view(torch.uint8).copy_(
            w13_weight.data.view(torch.uint8)
            .view(e, n // 2, 2, k)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(e, n, k)
        )
        # New tensors, not `.data` rebinds: `_setup_kernel` writes them into
        # the params' storage, which captured CUDA graphs read across reloads.
        w13_scale = (
            w13_weight_scale.data.view(e, n // 2, 2, -1)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(e, n, -1)
        )

        # Shuffle weights (as native FP4) and scales for AITER CK kernel layout
        w13 = rocm_aiter_ops.shuffle_weight_a16w4(
            w13_weight.data.view(torch.float4_e2m1fn_x2), 16, True
        )
        shuffled_w13_scale = rocm_aiter_ops.shuffle_scale_a16w4(
            w13_scale.view(-1, w13_scale.shape[-1]),
            num_experts,
            True,
        )

        w2 = rocm_aiter_ops.shuffle_weight_a16w4(
            w2_weight.data.view(torch.float4_e2m1fn_x2), 16, False
        )
        shuffled_w2_scale = rocm_aiter_ops.shuffle_scale_a16w4(
            w2_weight_scale.view(-1, w2_weight_scale.shape[-1]),
            num_experts,
            False,
        )

        # Permute bias to match de-interleaved weight layout
        if w13_bias is not None:
            w13_bias = (
                w13_bias.data.view(-1, n // 2, 2)
                .permute(0, 2, 1)
                .contiguous()
                .view(-1, n)
            )

        w13.is_shuffled = True
        w2.is_shuffled = True

        return (
            w13,
            w2,
            shuffled_w13_scale,
            shuffled_w2_scale,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend == Mxfp4MoeBackend.AITER_MXFP4_FP8:
        # W4A8: MXFP4 weights + static FP8 activations (triton kernel)
        from triton_kernels.numerics import InFlexData

        if w13_bias is not None:
            w13_bias = w13_bias.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.to(torch.float32)

        # Process static FP8 input scales (reduce to scalar, warn if not uniform)
        w13_input_scale = layer.w13_input_scale
        w2_input_scale = layer.w2_input_scale
        if w13_input_scale is None or w2_input_scale is None:
            raise ValueError(
                "W4A8 (AITER_MXFP4_FP8) requires static input scales, but found "
                "w13_input_scale or w2_input_scale is None."
            )
        if not all_close_1d(w13_input_scale) or not all_close_1d(w2_input_scale):
            logger.warning_once(
                "Found input_scales that are not equal for "
                "fp8 MoE layer. Using the maximum across experts "
                "for each layer."
            )
        w13_input_scale = w13_input_scale.max().to(torch.float32)
        w2_input_scale = w2_input_scale.max().to(torch.float32)

        # Swizzle weights for GFX950
        w13_weight, w13_flex, w13_scale = _swizzle_mxfp4(w13_weight, w13_weight_scale)
        w2_weight, w2_flex, w2_scale = _swizzle_mxfp4(w2_weight, w2_weight_scale)

        # Create InFlexData for activation scales
        lhs_data13 = InFlexData(scale=w13_input_scale)
        lhs_data2 = InFlexData(scale=w2_input_scale)

        # Create PrecisionConfig with both weight and activation info
        w13_precision_config = PrecisionConfig(
            **_mx_scale_kwargs(w13_scale),
            flex_ctx=FlexCtx(rhs_data=w13_flex, lhs_data=lhs_data13),
        )
        w2_precision_config = PrecisionConfig(
            **_mx_scale_kwargs(w2_scale),
            flex_ctx=FlexCtx(rhs_data=w2_flex, lhs_data=lhs_data2),
        )

        store_params_in_triton(layer, w13_weight=w13_weight, w2_weight=w2_weight)

        return (
            w13_weight,
            w2_weight,
            w13_precision_config,
            w2_precision_config,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend in TRITON_BACKENDS:
        if w13_bias is not None:
            w13_bias = w13_bias.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.to(torch.float32)

        scale_kwidth = _gfx1250_mx_scale_kwidth(mxfp4_backend, activation)
        w13_weight, w13_flex, w13_scale = _swizzle_mxfp4(
            w13_weight,
            w13_weight_scale,
            scale_kwidth=scale_kwidth,
        )
        w2_weight, w2_flex, w2_scale = _swizzle_mxfp4(
            w2_weight,
            w2_weight_scale,
            scale_kwidth=scale_kwidth,
        )

        w13_precision_config = PrecisionConfig(
            **_mx_scale_kwargs(w13_scale), flex_ctx=FlexCtx(rhs_data=w13_flex)
        )
        w2_precision_config = PrecisionConfig(
            **_mx_scale_kwargs(w2_scale), flex_ctx=FlexCtx(rhs_data=w2_flex)
        )

        # The swizzled weights and scales live in the params' storage.
        store_params_in_triton(
            layer,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
        )

        return (
            w13_weight,
            w2_weight,
            w13_precision_config,
            w2_precision_config,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.XPU:
        # No additional transformation needed for XPU backend
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.CPU:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            prepare_mxfp4_moe_layer_for_cpu,
        )

        packed_w13, packed_w2, packed_w13_scale, packed_w2_scale = (
            prepare_mxfp4_moe_layer_for_cpu(
                w13_weight.data,
                w2_weight.data,
                w13_weight_scale.data,
                w2_weight_scale.data,
            )
        )
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)
        return (
            packed_w13,
            packed_w2,
            packed_w13_scale,
            packed_w2_scale,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.EMULATION:
        w13_has_per_expert_scale = (
            w13_input_scale is not None
            and w13_input_scale.ndim == 1
            and not all_close_1d(w13_input_scale)
        )
        w2_has_per_expert_scale = (
            w2_input_scale is not None
            and w2_input_scale.ndim == 1
            and not all_close_1d(w2_input_scale)
        )
        if w13_has_per_expert_scale or w2_has_per_expert_scale:
            logger.warning_once(
                "Found input_scales that are not equal for OCP MX MoE "
                "emulation. Using the maximum across experts for each layer."
            )
        if w13_input_scale is not None:
            replace_parameter(
                layer, "w13_input_scale", w13_input_scale.max().to(torch.float32)
            )
        if w2_input_scale is not None:
            replace_parameter(
                layer, "w2_input_scale", w2_input_scale.max().to(torch.float32)
            )
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )
    else:
        raise ValueError(
            f"Unsupported mxfp4_backend: {mxfp4_backend}: "
            f"should be one of: {list(Mxfp4MoeBackend)}."
        )


def convert_weight_to_mxfp4_moe_kernel_format(
    mxfp4_backend: Mxfp4MoeBackend,
    layer: torch.nn.Module,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    _cache_permute_indices: dict[torch.Size, torch.Tensor] | None = None,
    activation: MoEActivation | None = None,
    use_separated_a4w4: bool = False,
    activation_quant_key: QuantKey | None = None,
    requested_activation_key: QuantKey | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    Union[torch.Tensor, "PrecisionConfig"],
    Union[torch.Tensor, "PrecisionConfig"],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Convert loaded weights into backend-specific kernel format.

    Supports CUTLASS, DeepGEMM, FlashInfer, TRTLLM MXFP8, Triton and Marlin
    backends.
    """
    if mxfp4_backend in B12X_BACKENDS:
        return (
            w13_weight.data,
            w2_weight.data,
            w13_weight_scale.data,
            w2_weight_scale.data,
            w13_bias,
            w2_bias,
        )

    if mxfp4_backend == Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4:
        return (
            w13_weight.data,
            w2_weight.data,
            _swizzle_cutlass_mxfp4_scales(w13_weight_scale.data),
            _swizzle_cutlass_mxfp4_scales(w2_weight_scale.data),
            w13_bias,
            w2_bias,
        )

    if mxfp4_backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        w13_weight_scale, w2_weight_scale = _pack_deepgemm_mxfp4_scales(
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
        )

        return (
            w13_weight.data,
            w2_weight.data,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    if mxfp4_backend == Mxfp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            stage_moe_weights_for_humming,
        )

        stage_moe_weights_for_humming(
            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        convert_to_humming_moe_kernel_format(
            layer,
            quant_config={"quant_method": "mxfp4"},
            input_schema=_humming_input_schema(activation_quant_key),
            allow_input_schema_fallback=False,
        )
        _warn_on_humming_bf16_fallback(
            layer, requested_activation_key or activation_quant_key
        )
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            getattr(layer, "w13_bias", None),
            getattr(layer, "w2_bias", None),
        )

    if mxfp4_backend in (Mxfp4MoeBackend.MARLIN, Mxfp4MoeBackend.BATCHED_MARLIN):
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        return prepare_moe_mxfp4_layer_for_marlin(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    num_experts = w13_weight.shape[0]
    intermediate_size = w2_weight.shape[2] * 2
    hidden_size = w13_weight.shape[2] * 2

    sf_block_size = 32  # mxfp4 block size

    if mxfp4_backend in TRTLLM_BACKENDS:
        assert _cache_permute_indices is not None
        from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
        from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

        w13_weight = w13_weight.data
        w2_weight = w2_weight.data
        w13_weight_scale = w13_weight_scale.data
        w2_weight_scale = w2_weight_scale.data
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        # Non-gated activations (relu2) have no gate rows to swap.
        if w13_weight.shape[1] == 2 * intermediate_size:
            # Swap w1/w3 and interleave to match TRTLLM SwiGLU convention.
            # Standard loading gives contiguous [w1/gate, w3/up].
            # TRTLLM kernel expects interleaved [w3_0, w1_0, w3_1, w1_1, ...].
            w1_weight = w13_weight[:, :intermediate_size, :]
            w3_weight = w13_weight[:, intermediate_size:, :]
            w13_weight = torch.stack([w3_weight, w1_weight], dim=2).reshape(
                w13_weight.shape
            )

            w1_scale = w13_weight_scale[:, :intermediate_size, :]
            w3_scale = w13_weight_scale[:, intermediate_size:, :]
            w13_weight_scale = torch.stack([w3_scale, w1_scale], dim=2).reshape(
                w13_weight_scale.shape
            )

            if w13_bias is not None:
                b1 = w13_bias[:, :intermediate_size]
                b3 = w13_bias[:, intermediate_size:]
                w13_bias = torch.stack([b3, b1], dim=2).reshape(w13_bias.shape)

        # Shuffle weights and scaling factors for transposed mma output.
        # Permute indices depend only on shape (cached by torch.Size),
        # so compute once and apply to all experts via batched indexing.
        epilogue_tile_m = 128

        # w13 weight permute
        w13_perm = get_w2_permute_indices_with_cache(
            _cache_permute_indices,
            w13_weight[0].view(torch.uint8),
            epilogue_tile_m,
        ).to(w13_weight.device)
        w13_weight = w13_weight.view(torch.uint8)[:, w13_perm].contiguous()

        # w13 scale permute + interleave
        w13_sf_perm = get_w2_permute_indices_with_cache(
            _cache_permute_indices,
            w13_weight_scale[0].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
        ).to(w13_weight_scale.device)
        w13_s = w13_weight_scale.view(torch.uint8)[:, w13_sf_perm].contiguous()
        E, N_s, K_s = w13_s.shape
        w13_weight_scale = (
            nvfp4_block_scale_interleave(w13_s.reshape(E * N_s, K_s))
            .reshape(num_experts, N_s, hidden_size // sf_block_size)
            .view(torch.float8_e4m3fn)
        )

        # w2 weight permute
        w2_perm = get_w2_permute_indices_with_cache(
            _cache_permute_indices,
            w2_weight[0].view(torch.uint8),
            epilogue_tile_m,
        ).to(w2_weight.device)
        w2_weight = w2_weight.view(torch.uint8)[:, w2_perm].contiguous()

        # w2 scale permute + interleave
        w2_sf_perm = get_w2_permute_indices_with_cache(
            _cache_permute_indices,
            w2_weight_scale[0].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
        ).to(w2_weight_scale.device)
        w2_s = w2_weight_scale.view(torch.uint8)[:, w2_sf_perm].contiguous()
        E2, N2_s, K2_s = w2_s.shape
        w2_weight_scale = (
            nvfp4_block_scale_interleave(w2_s.reshape(E2 * N2_s, K2_s))
            .reshape(num_experts, hidden_size, intermediate_size // sf_block_size)
            .view(torch.float8_e4m3fn)
        )

        # w13 bias permute
        if w13_bias is not None:
            w13_b_perm = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_bias[0].reshape(-1, 1),
                epilogue_tile_m,
            ).to(w13_bias.device)
            w13_bias = w13_bias.reshape(num_experts, -1, 1)[:, w13_b_perm].reshape(
                num_experts, -1
            )

        # w2 bias permute
        if w2_bias is not None:
            w2_b_perm = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_bias[0].reshape(-1, 1),
                epilogue_tile_m,
            ).to(w2_bias.device)
            w2_bias = w2_bias.reshape(num_experts, -1, 1)[:, w2_b_perm].reshape(
                num_experts, -1
            )

        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend in AITER_FLYDSL_MXFP4_BACKENDS:
        from aiter.ops.shuffle import (
            interleave_gate_up_rows,
            moe_shuffle_scale,
            moe_shuffle_weight,
        )

        fp4_dtype = torch.float4_e2m1fn_x2
        e8m0_dtype = torch.float8_e8m0fnu

        w13_raw = w13_weight.data.view(fp4_dtype)
        w2_raw = w2_weight.data.view(fp4_dtype)
        w13_scale_raw = w13_weight_scale.data.view(e8m0_dtype)
        w2_scale_raw = w2_weight_scale.data.view(e8m0_dtype)
        w13_scale_raw = w13_scale_raw.view(-1, w13_scale_raw.shape[-1])
        w2_scale_raw = w2_scale_raw.view(-1, w2_scale_raw.shape[-1])

        # gfx1250 FlyDSL only accepts gate/up-interleaved w13; must match
        # AiterFlydslMxfp4Experts' gate_mode.
        w13 = moe_shuffle_weight(
            w13_raw, num_experts, is_guinterleave=True, gate_up=True
        )
        w2 = moe_shuffle_weight(
            w2_raw, num_experts, is_guinterleave=False, gate_up=False
        )
        w13_scale = moe_shuffle_scale(
            w13_scale_raw, num_experts, is_guinterleave=True, gate_up=True
        )
        w2_scale = moe_shuffle_scale(
            w2_scale_raw, num_experts, is_guinterleave=False, gate_up=False
        )
        w13.is_shuffled = True
        w2.is_shuffled = True

        if w13_bias is not None:
            w13_bias = interleave_gate_up_rows(w13_bias.data.to(torch.float32))
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        return (w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)

    elif _aiter_mxfp4_internal_activation_quant(
        mxfp4_backend, activation, use_separated_a4w4
    ):
        # Initially introduced for DeepSeekV4

        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        if activation == MoEActivation.SITU:
            from aiter.utility.fp4_utils import e8m0_shuffle

            from vllm._aiter_ops import rocm_aiter_ops

            fp4_dtype = torch.float4_e2m1fn_x2
            e8m0_dtype = torch.float8_e8m0fnu
            guinterleave = rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved()
            w13 = rocm_aiter_ops.shuffle_weight_a16w4(
                w13_weight.data.view(fp4_dtype), 16, guinterleave
            )
            w2 = rocm_aiter_ops.shuffle_weight_a16w4(
                w2_weight.data.view(fp4_dtype), 16, False
            )
            w13_scale_raw = w13_weight_scale.data.view(e8m0_dtype)
            w2_scale_raw = w2_weight_scale.data.view(e8m0_dtype)
            w13_scale = rocm_aiter_ops.shuffle_scale_a16w4(
                w13_scale_raw.view(-1, w13_scale_raw.shape[-1]),
                num_experts,
                guinterleave,
            )
            w2_scale = e8m0_shuffle(w2_scale_raw.view(-1, w2_scale_raw.shape[-1]))
            w13.is_shuffled = True
            w2.is_shuffled = True
            return (w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)

        from aiter.ops.shuffle import shuffle_scale as _shuf_s
        from aiter.ops.shuffle import shuffle_weight as _shuf_w

        # DeepSeek V4.1 a4w4 uses ATOM's SEPARATED gate/up layout instead of
        # the default INTERLEAVE shuffle (INTERLEAVE + fp4x2 has no tuned
        # kernel and produces garbage output). Must match GateMode.SEPARATED
        # in rocm_aiter_moe.py.
        is_guinterleave = not use_separated_a4w4

        w13_weight = torch.nn.Parameter(
            _shuf_w(
                w13_weight.data.view(torch.float4_e2m1fn_x2),
                is_guinterleave=is_guinterleave,
                gate_up=True,
            ),
            requires_grad=False,
        )
        shuffled_w13_scale = _shuf_s(
            w13_weight_scale.reshape(-1, w13_weight_scale.shape[-1]),
            num_experts,
            is_guinterleave,
            True,
        )

        w2_weight = torch.nn.Parameter(
            _shuf_w(
                w2_weight.data.view(torch.float4_e2m1fn_x2),
                is_guinterleave=is_guinterleave,
                gate_up=False,
            ),
            requires_grad=False,
        )
        # use_gu_interleave
        shuffled_w2_scale = _shuf_s(
            w2_weight_scale.reshape(-1, w2_weight_scale.shape[-1]),
            num_experts,
            is_guinterleave,
            False,
        )

        w13_weight.is_shuffled = True
        w2_weight.is_shuffled = True

        return (
            w13_weight,
            w2_weight,
            shuffled_w13_scale,
            shuffled_w2_scale,
            w13_bias,
            w2_bias,
        )

    elif mxfp4_backend in TRITON_BACKENDS:
        if mxfp4_backend in (
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
            Mxfp4MoeBackend.TRITON,
        ):
            w13_weight = _interleave_gate_up_rows(w13_weight)
            w13_weight_scale = _interleave_gate_up_rows(w13_weight_scale)
            if w13_bias is not None:
                w13_bias = _interleave_gate_up_rows(w13_bias.to(torch.float32))
        else:
            if w13_bias is not None:
                w13_bias = w13_bias.to(torch.float32)

        if w2_bias is not None:
            w2_bias = w2_bias.to(torch.float32)

        scale_kwidth = _gfx1250_mx_scale_kwidth(mxfp4_backend, activation)
        w13_weight, w13_flex, w13_scale = _swizzle_mxfp4(
            w13_weight,
            w13_weight_scale,
            scale_kwidth=scale_kwidth,
        )
        w2_weight, w2_flex, w2_scale = _swizzle_mxfp4(
            w2_weight,
            w2_weight_scale,
            scale_kwidth=scale_kwidth,
        )

        w13_precision_config = PrecisionConfig(
            **_mx_scale_kwargs(w13_scale), flex_ctx=FlexCtx(rhs_data=w13_flex)
        )
        w2_precision_config = PrecisionConfig(
            **_mx_scale_kwargs(w2_scale), flex_ctx=FlexCtx(rhs_data=w2_flex)
        )

        # The swizzled weights and scales live in the params' storage.
        store_params_in_triton(
            layer,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
        )

        return (
            w13_weight,
            w2_weight,
            w13_precision_config,
            w2_precision_config,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend in (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    ):
        # Standard checkpoints store fused gate/up tensors as [w1; w3], while
        # FlashInfer CUTLASS consumes [w3; w1]. Keep weights, scales, and bias
        # in the same order before applying the backend-specific interleave.
        w13_weight = swap_w13_to_w31(w13_weight.data)
        w13_weight_scale = swap_w13_to_w31(w13_weight_scale.data)
        if w13_bias is not None:
            b1, b3 = torch.chunk(w13_bias.data, 2, dim=-1)
            w13_bias = torch.cat([b3, b1], dim=-1).to(torch.bfloat16)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.bfloat16)

        if mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8:
            from flashinfer import block_scale_interleave

            w13_scale_shape = w13_weight_scale.shape
            w13_weight_scale = block_scale_interleave(
                w13_weight_scale.view(torch.uint8)
            ).reshape(w13_scale_shape)

            w2_scale_shape = w2_weight_scale.shape
            w2_weight_scale = block_scale_interleave(
                w2_weight_scale.data.view(torch.uint8)
            ).reshape(w2_scale_shape)
        else:
            from flashinfer.fused_moe import (
                interleave_moe_scales_for_sm90_mixed_gemm,
                interleave_moe_weights_for_sm90_mixed_gemm,
            )

            w13_weight = interleave_moe_weights_for_sm90_mixed_gemm(
                w13_weight.contiguous(), "fp4"
            )
            w2_weight = interleave_moe_weights_for_sm90_mixed_gemm(
                w2_weight.data.contiguous(), "fp4"
            )
            w13_weight_scale = interleave_moe_scales_for_sm90_mixed_gemm(
                w13_weight_scale.to(torch.uint8)
            )
            w2_weight_scale = interleave_moe_scales_for_sm90_mixed_gemm(
                w2_weight_scale.data.to(torch.uint8)
            )

        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend in (
        Mxfp4MoeBackend.XPU,
        Mxfp4MoeBackend.EMULATION,
    ):
        # No additional transformation is needed: XPU consumes the checkpoint
        # layout directly, while emulation dequantizes that layout at runtime.
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend in (
        *AITER_SEPARATED_MXFP4_BACKENDS,
        Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
        Mxfp4MoeBackend.AITER_MXFP4_FP8,
    ):
        return convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=mxfp4_backend,
            layer=layer,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            w13_weight_scale=w13_weight_scale,
            w2_weight_scale=w2_weight_scale,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
            _cache_permute_indices=_cache_permute_indices,
            activation=activation,
        )
    elif mxfp4_backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
            mxfp4_moe_ep_weights,
        )

        # DeepGEMM and the Hopper/SM107 CuTeDSL kernels consume MXFP4 as
        # stored; CuTeDSL on SM100/SM103 gets bf16 and requantizes.
        weights = mxfp4_moe_ep_weights(
            FLASHINFER_MOE_EP_CUTEDSL
            if mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL
            else FLASHINFER_MOE_EP_DEEP_GEMM,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
        )
        return (
            weights.w13,
            weights.w2,
            weights.w13_scale,
            weights.w2_scale,
            w13_bias,
            w2_bias,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.CPU:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            prepare_mxfp4_moe_layer_for_cpu,
        )

        packed_w13, packed_w2, packed_w13_scale, packed_w2_scale = (
            prepare_mxfp4_moe_layer_for_cpu(
                w13_weight.data,
                w2_weight.data,
                w13_weight_scale.data,
                w2_weight_scale.data,
            )
        )
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)
        return (
            packed_w13,
            packed_w2,
            packed_w13_scale,
            packed_w2_scale,
            w13_bias,
            w2_bias,
        )
    else:
        raise ValueError(
            f"Unsupported mxfp4_backend for Mxfp4MoEMethod: {mxfp4_backend}. "
            "Expected TRTLLM, FlashInfer CUTLASS, Triton, AITER, XPU, "
            "CPU, or emulation backend."
        )


def make_mxfp4_moe_quant_config(
    mxfp4_backend: Mxfp4MoeBackend,
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    swiglu_limit: float | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    layer: "RoutedExperts | None" = None,
    moe_config: FusedMoEConfig | None = None,
    activation_key: QuantKey | None = None,
) -> FusedMoEQuantConfig | None:
    """Create a FusedMoEQuantConfig for the given MXFP4 backend.

    Pass `moe_config` and the `activation_key` given to backend selection to set
    the AITER experts' `deferred_activation_key`; the user override applies to
    `activation_key` here as it does there."""
    # DeepSeek separated A4W4 and native SiTUv2 A4W4 quantize inside
    # AITER. Keep the W4A16 config for BF16 transport and call-time padding.
    # NOTE: we should see why #61962 only acted on MORI. This should be removed.
    aiter_internal_a4w4 = (
        mxfp4_backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP4
        and moe_config is not None
        and _aiter_mxfp4_internal_activation_quant(
            mxfp4_backend, moe_config.activation, moe_config.use_mxfp4_w4a4_dsv4
        )
    )

    if mxfp4_backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        # The megakernel quantizes activations itself and owns its scales.
        return FusedMoEQuantConfig.make("nvfp4", weight_dtype="mxfp4")
    if mxfp4_backend == Mxfp4MoeBackend.B12X_MXFP4_MXFP8:
        return mxfp4_mxfp8_moe_quant_config(
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    if mxfp4_backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            GroupShape,
        )

        # DeepGEMM FP4 uses FP8 per-token-group activation quantization
        # with block 128, matching the FP8 DeepGEMM path.
        _fp8_dtype = current_platform.fp8_dtype()
        _block_shape = GroupShape(128, 128)
        return FusedMoEQuantConfig(
            _a1=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
            _a2=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
            _w1=FusedMoEQuantDesc("mxfp4", None, w1_scale, None, None, w1_bias),
            _w2=FusedMoEQuantDesc("mxfp4", None, w2_scale, None, None, w2_bias),
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8:
        # TRTLLM kernel expects non-swizzled mxfp8 activation scales.
        return mxfp4_mxfp8_moe_quant_config(
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
            mx_alignment=256,
            is_scale_swizzled=False,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8:
        # CUTLASS kernel expects swizzled mxfp8 activation scales.
        return mxfp4_mxfp8_moe_quant_config(
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
            is_scale_swizzled=True,
        )
    elif mxfp4_backend == Mxfp4MoeBackend.AITER_MXFP4_FP8:
        # W4A8: MXFP4 weights + static FP8 activations
        return mxfp4_w4a8_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            block_shape=None,
            gemm1_clamp_limit=swiglu_limit,
        )
    elif (
        mxfp4_backend
        in (
            *AITER_SEPARATED_MXFP4_BACKENDS,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
            Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
        )
        and not aiter_internal_a4w4
    ):
        return ocp_mx_moe_quant_config(
            quant_dtype="mxfp4",
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    elif (
        mxfp4_backend
        in (
            Mxfp4MoeBackend.B12X_MXFP4_BF16,
            Mxfp4MoeBackend.MARLIN,
            Mxfp4MoeBackend.BATCHED_MARLIN,
            Mxfp4MoeBackend.TRITON,
            Mxfp4MoeBackend.TRITON_UNFUSED,
            Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
            Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
            *AITER_INTERLEAVED_MXFP4_BACKENDS,
            *AITER_FLYDSL_MXFP4_BACKENDS,
            Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
            Mxfp4MoeBackend.CPU,
        )
        or aiter_internal_a4w4
        or (
            mxfp4_backend == Mxfp4MoeBackend.XPU
            and _backend_activation_key(mxfp4_backend) is None
        )
    ):
        quant_config = mxfp4_w4a16_moe_quant_config(
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
        if moe_config is not None and mxfp4_backend in (
            *AITER_SITUV2_BACKENDS,
            *AITER_FLYDSL_MXFP4_BACKENDS,
            Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8,
        ):
            # Weight post-processing and lazy init may run without a current
            # vLLM config, so there is no user override to apply.
            if get_current_vllm_config_or_none() is not None:
                activation_key = _resolve_activation_key(activation_key)
            quant_config.deferred_activation_key = _aiter_deferred_activation_key(
                mxfp4_backend, moe_config, activation_key
            )
        return quant_config
    elif mxfp4_backend == Mxfp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.quantization.utils.humming import (
            get_humming_moe_quant_config,
        )

        assert layer is not None
        return get_humming_moe_quant_config(
            layer,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    else:
        return ocp_mx_moe_quant_config(
            quant_dtype="mxfp4",
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )


_MXFP4_SCHEME_CANDIDATES: list[tuple[QuantKey, QuantKey | None]] = [
    (kMxfp4Static, kMxfp4Dynamic),
    (kMxfp4Static, kMxfp8Dynamic),
    (kMxfp4Static, kFp8Dynamic128Sym),
    (kMxfp4Static, kFp8StaticTensorSym),
    (kMxfp4Static, None),
]


def _mxfp4_quant_keys_for_experts(
    experts_cls: type[mk.FusedMoEExperts],
    mxfp4_backend: Mxfp4MoeBackend,
) -> tuple[QuantKey | None, QuantKey | None]:
    if mxfp4_backend in (
        *AITER_SITUV2_BACKENDS,
        *AITER_FLYDSL_MXFP4_BACKENDS,
        Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP4,
        Mxfp4MoeBackend.AITER_MXFP4_A_MIXED_MXFP8,
    ):
        return kMxfp4Static, _backend_activation_key(mxfp4_backend)
    for weight_key, activation_key in _MXFP4_SCHEME_CANDIDATES:
        if experts_cls._supports_quant_scheme(weight_key, activation_key):
            return weight_key, activation_key
    return kMxfp4Static, _backend_activation_key(mxfp4_backend)


def _validate_mxfp4_experts_config(
    experts_cls: type[mk.FusedMoEExperts],
    moe_config: FusedMoEConfig,
    mxfp4_backend: Mxfp4MoeBackend,
) -> None:
    """Fail closed when a caller bypasses the oracle and picks experts directly."""
    activation_format = moe_config.activation_format
    weight_key, activation_key = _mxfp4_quant_keys_for_experts(
        experts_cls, mxfp4_backend
    )
    supported, reason = experts_cls.is_supported_config(
        experts_cls,
        moe_config,
        weight_key,
        activation_key,
        activation_format,
    )
    if not supported:
        raise ValueError(
            f"{experts_cls.__name__} does not support this MoE deployment"
            f"{f' since {reason}' if reason else ''}."
        )


def make_mxfp4_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    mxfp4_backend: Mxfp4MoeBackend,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> mk.FusedMoEKernel:
    """Create a FusedMoEKernel for the given MXFP4 backend."""
    _validate_mxfp4_experts_config(experts_cls, moe_config, mxfp4_backend)

    expert_input_alignment = 1
    if mxfp4_backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4:
        from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout

        expert_input_alignment = get_mk_alignment_for_contiguous_layout()[0]

    kernel = make_moe_kernel(
        moe_quant_config,
        moe_config,
        experts_cls,
        routing_tables,
        prepare_finalize_kwargs={
            "expert_input_alignment": expert_input_alignment,
        },
        experts_log="Using %s",
    )
    if current_platform.is_rocm():
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterExperts,
            aiter_mxfp4_q_dtype_a,
        )

        experts = getattr(kernel, "fused_experts", None)
        if isinstance(experts, AiterExperts):
            # The selected backend decides the activation dtype AITER is passed.
            experts.q_dtype_a = aiter_mxfp4_q_dtype_a(moe_config, mxfp4_backend)
    return kernel
