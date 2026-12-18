# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import torch

# Fused experts and PrepareFinalize imports
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
    BatchedDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import DeepGemmExperts
from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
    BatchedTritonExperts,
    NaiveBatchedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    cutlass_fp4_supported,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    cutlass_fp8_supported,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import (
    has_flashinfer_cutlass_fused_moe,
    has_flashinfer_nvlink_one_sided,
    has_flashinfer_trtllm_fused_moe,
)
from vllm.utils.import_utils import (
    has_aiter,
    has_deep_ep,
    has_deep_ep_v2,
    has_deep_gemm,
    has_mori,
    mori_epv2_unavailable_reason,
)


@dataclass(slots=True)
class TestMoEQuantConfig:
    quant_dtype: torch.dtype | str | None
    per_out_ch_quant: bool
    per_act_token_quant: bool
    block_shape: list[int] | None
    # Weight dtype, when it differs from the activation quant_dtype (e.g.
    # MXFP4 W4A16, where weights are mxfp4 but activations are unquantized).
    # Defaults to quant_dtype, mirroring FusedMoEQuantConfig.make()'s own
    # weight_dtype fallback.
    weight_dtype: torch.dtype | str | None = None


@dataclass(slots=True)
class PrepareFinalizeInfo:
    activation_format: mk.FusedMoEActivationFormat
    supported_dtypes: list[torch.dtype | str]
    blocked_quantization_support: bool
    backend: str | None
    supports_apply_weight_on_input: bool = True


@dataclass(slots=True)
class ExpertInfo:
    activation_format: mk.FusedMoEActivationFormat
    supported_dtypes: list[torch.dtype | str]
    blocked_quantization_support: bool
    needs_matching_quant: bool = False
    needs_deep_gemm: bool = False
    needs_aiter: bool = False


PREPARE_FINALIZE_INFO: dict[
    type[mk.FusedMoEPrepareAndFinalizeModular], PrepareFinalizeInfo
] = {}
EXPERT_INFO: dict[type[mk.FusedMoEExpertsModular], ExpertInfo] = {}
MK_ALL_PREPARE_FINALIZE_TYPES: list[type[mk.FusedMoEPrepareAndFinalizeModular]] = []
MK_MULTI_GPU_PREPARE_FINALIZE_TYPES: list[
    type[mk.FusedMoEPrepareAndFinalizeModular]
] = []
MK_SINGLE_GPU_PREPARE_FINALIZE_TYPES: list[
    type[mk.FusedMoEPrepareAndFinalizeModular]
] = []
MK_FUSED_EXPERT_TYPES: list[type[mk.FusedMoEExpertsModular]] = []

standard_format = mk.FusedMoEActivationFormat.Standard
padded_standard_format = mk.FusedMoEActivationFormat.PaddedStandard
batched_format = mk.FusedMoEActivationFormat.BatchedExperts
common_float_types: list[torch.dtype | str] = [
    current_platform.fp8_dtype(),
    torch.bfloat16,
    torch.float16,
    torch.float32,
]
common_float_and_int_types = common_float_types + [torch.int8]
mxfp4_types: list[torch.dtype | str] = ["mxfp4"]
mxfp8_types: list[torch.dtype | str] = ["mxfp8"]
nvfp4_types = ["nvfp4"]
fp8_types = [current_platform.fp8_dtype()]


def register_prepare_and_finalize(
    kind,
    activation_format: mk.FusedMoEActivationFormat,
    supported_dtypes: list[torch.dtype | str],
    blocked_quantization_support: bool,
    backend: str | None,
    force_multigpu: bool = False,
    supports_apply_weight_on_input: bool = True,
):
    global PREPARE_FINALIZE_INFO
    global MK_ALL_PREPARE_FINALIZE_TYPES
    global MK_MULTI_GPU_PREPARE_FINALIZE_TYPES
    global MK_SINGLE_GPU_PREPARE_FINALIZE_TYPES
    assert kind not in PREPARE_FINALIZE_INFO

    PREPARE_FINALIZE_INFO[kind] = PrepareFinalizeInfo(
        activation_format,
        supported_dtypes,
        blocked_quantization_support,
        backend,
        supports_apply_weight_on_input,
    )
    MK_ALL_PREPARE_FINALIZE_TYPES.append(kind)
    if backend is not None or force_multigpu:
        MK_MULTI_GPU_PREPARE_FINALIZE_TYPES.append(kind)
    else:
        MK_SINGLE_GPU_PREPARE_FINALIZE_TYPES.append(kind)


def register_experts(
    kind,
    activation_format: mk.FusedMoEActivationFormat,
    supported_dtypes: list[torch.dtype | str],
    blocked_quantization_support: bool,
    needs_matching_quant: bool = False,
    needs_deep_gemm: bool = False,
    needs_aiter: bool = False,
):
    global EXPERT_INFO
    global MK_FUSED_EXPERT_TYPES
    assert kind not in EXPERT_INFO

    EXPERT_INFO[kind] = ExpertInfo(
        activation_format,
        supported_dtypes,
        blocked_quantization_support,
        needs_matching_quant,
        needs_deep_gemm,
        needs_aiter,
    )

    MK_FUSED_EXPERT_TYPES.append(kind)


def prepare_finalize_info(kind) -> PrepareFinalizeInfo:
    info = PREPARE_FINALIZE_INFO.get(kind)
    assert info is not None
    return info


def expert_info(kind) -> ExpertInfo:
    info = EXPERT_INFO.get(kind)
    assert info is not None
    return info


register_prepare_and_finalize(
    MoEPrepareAndFinalizeNoDPEPModular,
    standard_format,
    common_float_types + mxfp4_types + mxfp8_types,
    blocked_quantization_support=True,
    backend=None,
)

register_experts(
    BatchedTritonExperts,
    batched_format,
    common_float_types,
    blocked_quantization_support=True,
    needs_matching_quant=True,
)

register_experts(
    TritonExperts,
    standard_format,
    common_float_and_int_types,
    blocked_quantization_support=True,
    needs_matching_quant=True,
)

register_experts(
    NaiveBatchedExperts,
    batched_format,
    common_float_and_int_types,
    blocked_quantization_support=True,
)

if RocmTritonMxfp4Mxfp8Experts._supports_current_device():
    register_experts(
        RocmTritonMxfp4Mxfp8Experts,
        standard_format,
        mxfp4_types + mxfp8_types,
        blocked_quantization_support=True,
    )

# Disable on blackwell for now
if has_deep_ep() and not current_platform.has_device_capability(100):
    from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import (
        DeepEPHTPrepareAndFinalize,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import (
        DeepEPLLPrepareAndFinalize,
    )

    register_prepare_and_finalize(
        DeepEPHTPrepareAndFinalize,
        standard_format,
        common_float_types,
        blocked_quantization_support=True,
        backend="deepep_high_throughput",
    )

    register_prepare_and_finalize(
        DeepEPLLPrepareAndFinalize,
        batched_format,
        common_float_types,
        blocked_quantization_support=True,
        backend="deepep_low_latency",
    )

if has_deep_ep_v2() and current_platform.has_device_capability(100):
    from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 import (
        DeepEPV2PrepareAndFinalize,
    )

    register_prepare_and_finalize(
        DeepEPV2PrepareAndFinalize,
        padded_standard_format,
        common_float_types,
        blocked_quantization_support=True,
        backend="deepep_v2",
    )

if has_mori():
    from vllm.model_executor.layers.fused_moe.prepare_finalize.mori import (
        MoriPrepareAndFinalize,
    )
    from vllm.platforms.rocm import get_cdna_version

    register_prepare_and_finalize(
        MoriPrepareAndFinalize,
        standard_format,
        fp8_types,
        blocked_quantization_support=True,
        backend="mori_high_throughput",
        supports_apply_weight_on_input=False,
    )

    # Config.make_env_data pins mori_ep_v2=True, which skips the EPv1 fallback
    # in RocmPlatform.check_and_update_config, so apply its EPv2 gate here.
    if get_cdna_version() >= 4 and mori_epv2_unavailable_reason() is None:
        from vllm.model_executor.layers.fused_moe.prepare_finalize.mori_epv2 import (
            MoriEPv2PrepareAndFinalize,
        )

        register_prepare_and_finalize(
            MoriEPv2PrepareAndFinalize,
            standard_format,
            [torch.bfloat16],
            blocked_quantization_support=False,
            backend="mori",
            supports_apply_weight_on_input=False,
        )

if has_flashinfer_cutlass_fused_moe() and current_platform.has_device_capability(100):
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_two_sided import (  # noqa: E501
        FlashInferNVLinkTwoSidedPrepareAndFinalize,
    )

    register_prepare_and_finalize(
        FlashInferNVLinkTwoSidedPrepareAndFinalize,
        standard_format,
        nvfp4_types + fp8_types,
        blocked_quantization_support=True,
        backend=None,
        force_multigpu=True,
        supports_apply_weight_on_input=False,
    )

    register_experts(
        FlashInferExperts,
        standard_format,
        nvfp4_types + fp8_types,
        blocked_quantization_support=True,
        # Note: this is a hack to get it to run for now
    )

if (
    has_flashinfer_nvlink_one_sided()
    and has_flashinfer_cutlass_fused_moe()
    and current_platform.has_device_capability(100)
):
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_one_sided import (  # noqa: E501
        FlashInferNVLinkOneSidedPrepareAndFinalize,
    )

    register_prepare_and_finalize(
        FlashInferNVLinkOneSidedPrepareAndFinalize,
        standard_format,
        nvfp4_types,
        blocked_quantization_support=False,
        backend="flashinfer_nvlink_one_sided",
        supports_apply_weight_on_input=False,
    )

if has_flashinfer_cutlass_fused_moe() and current_platform.has_device_capability(100):
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsModular,
    )

    register_experts(
        TrtLlmNvFp4ExpertsModular,
        standard_format,
        nvfp4_types,
        blocked_quantization_support=False,
    )

if has_flashinfer_trtllm_fused_moe() and current_platform.has_device_capability(100):
    from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
        TrtLlmFp8ExpertsModular,
    )

    register_experts(
        TrtLlmFp8ExpertsModular,
        padded_standard_format,
        fp8_types,
        blocked_quantization_support=True,
    )

if has_aiter():
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterFp8BlockExperts,
        AiterFp8ChannelExperts,
        AiterFp8TensorExperts,
        AiterMxfp4Experts,
        AiterUnquantizedExperts,
    )

    # Registration dtypes gate which quant configs the modular-kernel test
    # harness will ever pair with a given class (see Config.is_valid()):
    # they must match what each subclass's _supports_quant_scheme() actually
    # declares, or the harness will generate a case the class rejects.
    for aiter_experts_cls, aiter_supported_dtypes in (
        (AiterUnquantizedExperts, common_float_types),
        (AiterFp8BlockExperts, fp8_types),
        (AiterFp8TensorExperts, fp8_types),
        (AiterFp8ChannelExperts, fp8_types),
        (AiterMxfp4Experts, mxfp4_types),
    ):
        register_experts(
            aiter_experts_cls,
            standard_format,
            aiter_supported_dtypes,
            blocked_quantization_support=True,
            needs_aiter=True,
        )
else:
    # None sentinels stand in for the class names when the backend is unavailable.
    AiterUnquantizedExperts = None  # type: ignore[misc]
    AiterFp8BlockExperts = None  # type: ignore[misc]
    AiterFp8TensorExperts = None  # type: ignore[misc]
    AiterFp8ChannelExperts = None  # type: ignore[misc]
    AiterMxfp4Experts = None  # type: ignore[misc]

if has_deep_gemm() and is_deep_gemm_supported():
    register_experts(
        BatchedDeepGemmExperts,
        batched_format,
        fp8_types,
        blocked_quantization_support=True,
        needs_matching_quant=False,
        needs_deep_gemm=True,
    )
    register_experts(
        DeepGemmExperts,
        standard_format,
        fp8_types,
        blocked_quantization_support=True,
        needs_matching_quant=False,
        needs_deep_gemm=True,
    )
    register_experts(
        TritonOrDeepGemmExperts,
        standard_format,
        common_float_and_int_types,
        blocked_quantization_support=True,
        needs_matching_quant=True,
        needs_deep_gemm=True,
    )

if cutlass_fp8_supported():
    from vllm.model_executor.layers.fused_moe import (
        CutlassBatchedExpertsFp8,
        CutlassExpertsFp8,
    )

    register_experts(
        CutlassExpertsFp8,
        standard_format,
        fp8_types,
        blocked_quantization_support=False,
    )
    register_experts(
        CutlassBatchedExpertsFp8,
        batched_format,
        fp8_types,
        blocked_quantization_support=False,
    )
else:
    # None sentinels stand in for the class names when the backend is unavailable.
    CutlassBatchedExpertsFp8 = None  # type: ignore[misc]
    CutlassExpertsFp8 = None  # type: ignore[misc]

if cutlass_fp4_supported():
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        CutlassExpertsFp4,
    )

    register_experts(
        CutlassExpertsFp4,
        standard_format,
        nvfp4_types,
        blocked_quantization_support=True,
    )
else:
    # None sentinels stand in for the class names when the backend is unavailable.
    CutlassExpertsFp4 = None  # type: ignore[misc]

MK_QUANT_CONFIGS: list[TestMoEQuantConfig | None] = [
    None,
    # per-channel / per-column weights and per-tensor activations
    TestMoEQuantConfig(
        quant_dtype=current_platform.fp8_dtype(),
        per_out_ch_quant=True,
        per_act_token_quant=False,
        block_shape=None,
    ),
    # per-channel / per-column weights and per-token activations
    TestMoEQuantConfig(
        quant_dtype=current_platform.fp8_dtype(),
        per_out_ch_quant=True,
        per_act_token_quant=True,
        block_shape=None,
    ),
    # per-tensor weights and per-tensor activations
    TestMoEQuantConfig(
        quant_dtype=current_platform.fp8_dtype(),
        per_out_ch_quant=False,
        per_act_token_quant=False,
        block_shape=None,
    ),
    # per-tensor weights and per-token activations
    TestMoEQuantConfig(
        quant_dtype=current_platform.fp8_dtype(),
        per_out_ch_quant=False,
        per_act_token_quant=True,
        block_shape=None,
    ),
    # block-quantized weights and 128 block per-token activations
    TestMoEQuantConfig(
        quant_dtype=current_platform.fp8_dtype(),
        per_out_ch_quant=False,
        per_act_token_quant=False,
        block_shape=[128, 128],
    ),
    # TODO (varun) : Should we test the following combinations ?
    # block-quantized weights and per-token activations
    # block-quantized weights and per-tensor activations
]

if cutlass_fp4_supported() or has_flashinfer_cutlass_fused_moe():
    MK_QUANT_CONFIGS += [
        TestMoEQuantConfig(
            quant_dtype="nvfp4",
            per_out_ch_quant=False,
            per_act_token_quant=False,
            block_shape=None,
        ),
    ]

if has_aiter():
    MK_QUANT_CONFIGS += [
        # W4A16: weights are mxfp4, activations are unquantized.
        TestMoEQuantConfig(
            quant_dtype=None,
            weight_dtype="mxfp4",
            per_out_ch_quant=False,
            per_act_token_quant=False,
            block_shape=None,
        ),
        # W4A4: weights and activations are both mxfp4 (weight_dtype
        # defaults to quant_dtype).
        TestMoEQuantConfig(
            quant_dtype="mxfp4",
            per_out_ch_quant=False,
            per_act_token_quant=False,
            block_shape=None,
        ),
    ]


def make_fused_experts(
    fused_experts_type: type[mk.FusedMoEExpertsModular],
    moe: FusedMoEConfig,
    quant_config: FusedMoEQuantConfig,
    num_dispatchers: int,
    N: int,
) -> mk.FusedMoEExpertsModular:
    if fused_experts_type.activation_format().is_batched:
        kwargs = {
            "moe_config": moe,
            "quant_config": quant_config,
            "max_num_tokens": moe.max_num_tokens,
            "num_dispatchers": num_dispatchers,
        }
    else:
        kwargs = {
            "moe_config": moe,
            "quant_config": quant_config,
        }

    torch.set_printoptions(threshold=0, edgeitems=0, linewidth=10000)

    print(f"Making {fused_experts_type.__class__.__name__} {kwargs} ...")
    experts = fused_experts_type(**kwargs)

    torch.set_printoptions(threshold=1000, edgeitems=5, linewidth=80)

    return experts
