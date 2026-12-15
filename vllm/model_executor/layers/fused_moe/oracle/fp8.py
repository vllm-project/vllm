# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from enum import Enum

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.config.kernel import MoEBackend
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    fp8_w8a8_moe_quant_config,
    fp8_w8a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.base import (
    _UNSET,
    MoEKernelOracle,
    Rejection,
    make_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.utils.humming import prioritize_humming
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    create_fp8_quant_key,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.model_executor.utils import (
    refill_derived,
    replace_parameter,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import should_auto_disable_deep_gemm
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)


class Fp8MoeBackend(Enum):
    # No kernel backend. Used for:
    # - out-of-tree platforms (OOT/TPU) without a supported registered backend;
    # - requantization sources (checkpoint methods that only dequantize weights
    #   for an online method), see `MoEKernelOracle.placeholder_backend`.
    NONE = "NONE"
    # A registered platform backend; the selected experts class carries behavior.
    OOT = "OOT"
    FLASHINFER_TRTLLM = "FLASHINFER_TRTLLM"
    FLASHINFER_CUTLASS = "FLASHINFER_CUTLASS"
    FLASHINFER_MOE_EP_CUTEDSL = "FLASHINFER_MOE_EP_CUTEDSL"
    DEEPGEMM = "DEEPGEMM"
    BATCHED_DEEPGEMM = "BATCHED_DEEPGEMM"
    MARLIN = "MARLIN"
    HUMMING = "HUMMING"
    TRITON = "TRITON"
    BATCHED_TRITON = "BATCHED_TRITON"
    AITER = "AITER"
    VLLM_CUTLASS = "VLLM_CUTLASS"
    BATCHED_VLLM_CUTLASS = "BATCHED_VLLM_CUTLASS"
    XPU = "XPU"
    # CPU FP8 W8A16 (BF16 activations); CPU_W8A8 needs native AMX-FP8.
    CPU = "CPU"
    CPU_W8A8 = "CPU_W8A8"
    HPC = "HPC"
    # Dequantize-to-BF16 emulation for MXFP8 on devices without a native
    # MXFP8 MoE kernel (e.g. ROCm). Weights pass through unchanged here.
    EMULATION = "EMULATION"
    # MXFP8 MoE via a Triton ``dot_scaled`` kernel that lowers to CDNA4
    # (gfx950) native MX matrix-core ops. Weights stay in MXFP8 (no load-time
    # format conversion); the FP8 values + E8M0 scales are consumed directly.
    TRITON_MXFP8 = "TRITON_MXFP8"
    # MXFP8 MoE via AITER (FlyDSL two-stage grouped GEMM) on gfx950.
    AITER_MXFP8 = "AITER_MXFP8"
    # MXFP8 MoE via AITER Triton moe_gemm_a8w8 on gfx942.
    AITER_TRITON_MXFP8_MXFP8 = "AITER_TRITON_MXFP8_MXFP8"
    # MXFP8 MoE via FlashInfer CuteDSL masked grouped GEMMs on the batched
    # activation format (e.g. DeepEP low-latency) on SM100/SM103.
    FLASHINFER_CUTEDSL_BATCHED = "FLASHINFER_CUTEDSL_BATCHED"


def _get_priority_backends(
    moe_config: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> list[Fp8MoeBackend]:
    """Get available backends in priority order based on platform and config.

    This function can be extended to become more complex as needed.
    """
    _AVAILABLE_BACKENDS = [
        Fp8MoeBackend.AITER,
        Fp8MoeBackend.FLASHINFER_TRTLLM,
        Fp8MoeBackend.FLASHINFER_CUTLASS,
        Fp8MoeBackend.DEEPGEMM,
        Fp8MoeBackend.VLLM_CUTLASS,
        Fp8MoeBackend.TRITON,
        Fp8MoeBackend.MARLIN,
        Fp8MoeBackend.HUMMING,
        Fp8MoeBackend.BATCHED_DEEPGEMM,
        Fp8MoeBackend.BATCHED_VLLM_CUTLASS,
        Fp8MoeBackend.BATCHED_TRITON,
        Fp8MoeBackend.XPU,
        Fp8MoeBackend.CPU_W8A8,
        Fp8MoeBackend.CPU,
        Fp8MoeBackend.HPC,
    ]
    _AVAILABLE_BACKENDS = prioritize_humming(_AVAILABLE_BACKENDS)

    def _move_to_front(backends: list[Fp8MoeBackend], backend: Fp8MoeBackend) -> None:
        backends.insert(0, backends.pop(backends.index(backend)))

    # With DeepEP v2 contiguous layout (do_expand=False), tensors are
    # worst-case allocated with padding. TrtLLM's tile-level skipping
    # avoids wasted compute on padding rows; other backends process all rows.
    if (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and moe_config.moe_parallel_config.use_deepep_v2_kernels
        and activation_key == kFp8Dynamic128Sym
        and weight_key == kFp8Static128BlockSym
    ):
        _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.FLASHINFER_TRTLLM)

    # On Hopper for Block Fp8, prefer Triton for TP and FI CUTLASS for EP.
    if (
        current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and activation_key == kFp8Dynamic128Sym
        and weight_key == kFp8Static128BlockSym
    ):
        if moe_config.moe_parallel_config.ep_size > 1:
            _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.FLASHINFER_CUTLASS)
        else:
            _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.TRITON)

    if current_platform.is_xpu():
        # XPU platform supports TritonExperts and XPUExpertsFp8,
        # move XPU backend to the front.
        _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.XPU)

    if current_platform.is_cpu():
        # W8A8 first: it falls through to the W8A16 backend whenever the
        # hardware (AMX-FP8) or the config isn't supported.
        _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.CPU)
        _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.CPU_W8A8)

    return _AVAILABLE_BACKENDS


def backend_to_kernel_cls(
    backend: Fp8MoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    if backend == Fp8MoeBackend.FLASHINFER_TRTLLM:
        from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (  # noqa: E501
            TrtLlmFp8ExpertsModular,
            TrtLlmFp8ExpertsMonolithic,
        )

        return [TrtLlmFp8ExpertsMonolithic, TrtLlmFp8ExpertsModular]

    elif backend == Fp8MoeBackend.FLASHINFER_CUTLASS:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (  # noqa: E501
            FlashInferExperts,
        )

        return [FlashInferExperts]

    elif backend == Fp8MoeBackend.FLASHINFER_MOE_EP_CUTEDSL:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (
            FlashInferMoeEpExperts,
        )

        return [FlashInferMoeEpExperts]

    elif backend == Fp8MoeBackend.DEEPGEMM:
        from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
            TritonOrDeepGemmExperts,
        )

        return [TritonOrDeepGemmExperts]

    elif backend == Fp8MoeBackend.BATCHED_DEEPGEMM:
        from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
            BatchedDeepGemmExperts,
        )

        return [BatchedDeepGemmExperts]

    elif backend == Fp8MoeBackend.HUMMING:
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

    elif backend == Fp8MoeBackend.MARLIN:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )

        return [MarlinExperts]

    elif backend == Fp8MoeBackend.TRITON:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )

        return [TritonExperts]

    elif backend == Fp8MoeBackend.BATCHED_TRITON:
        from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
            BatchedTritonExperts,
        )

        return [BatchedTritonExperts]

    elif backend == Fp8MoeBackend.AITER:
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterFp8BlockExperts,
            AiterFp8ChannelExperts,
            AiterFp8TensorExperts,
        )

        return [AiterFp8BlockExperts, AiterFp8TensorExperts, AiterFp8ChannelExperts]

    elif backend == Fp8MoeBackend.VLLM_CUTLASS:
        from vllm.model_executor.layers.fused_moe.experts.triton_cutlass_moe import (
            TritonOrCutlassExperts,
        )

        return [TritonOrCutlassExperts]

    elif backend == Fp8MoeBackend.BATCHED_VLLM_CUTLASS:
        from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
            CutlassBatchedExpertsFp8,
        )

        return [CutlassBatchedExpertsFp8]

    elif backend == Fp8MoeBackend.XPU:
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
            XPUExpertsBlockFp8,
            XPUExpertsFp8,
            XPUExpertsMxFp8,
        )

        return [XPUExpertsFp8, XPUExpertsMxFp8, XPUExpertsBlockFp8]

    elif backend == Fp8MoeBackend.CPU:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUExpertsFp8,
        )

        return [CPUExpertsFp8]

    elif backend == Fp8MoeBackend.CPU_W8A8:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUExpertsFp8W8A8,
        )

        return [CPUExpertsFp8W8A8]

    elif backend == Fp8MoeBackend.HPC:
        from vllm.model_executor.layers.fused_moe.hpc_moe import (
            HPCExperts,
        )

        return [HPCExperts]

    else:
        raise ValueError(f"Unknown FP8 MoE backend: {backend.value}")


def map_fp8_backend(runner_backend: MoEBackend) -> Fp8MoeBackend:
    """Map a user-facing name to its FP8 backend enum value."""
    backend, _ = _resolve_fp8_backend(runner_backend)
    return backend


def _resolve_fp8_backend(
    runner_backend: MoEBackend,
) -> tuple[Fp8MoeBackend, type[mk.FusedMoEExperts] | None]:
    """Resolve an explicit name, including its experts class for OOT names."""
    mapping = {
        "triton": Fp8MoeBackend.TRITON,
        "deep_gemm": Fp8MoeBackend.DEEPGEMM,
        "cutlass": Fp8MoeBackend.VLLM_CUTLASS,
        "flashinfer_trtllm": Fp8MoeBackend.FLASHINFER_TRTLLM,
        "flashinfer_cutlass": Fp8MoeBackend.FLASHINFER_CUTLASS,
        "flashinfer_moe_ep_cutedsl": Fp8MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        "marlin": Fp8MoeBackend.MARLIN,
        "humming": Fp8MoeBackend.HUMMING,
        "aiter": Fp8MoeBackend.AITER,
        "hpc": Fp8MoeBackend.HPC,
    }
    if backend := mapping.get(runner_backend):
        return backend, None
    oot_backends = Fp8MoEKernelOracle.get_oot_backends()
    if experts_cls := oot_backends.get(runner_backend):
        return Fp8MoeBackend.OOT, experts_cls
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for FP8 MoE. "
        f"Expected one of {[*mapping, *oot_backends]}."
    )


def _maybe_batched_fp8_backend(
    backend: Fp8MoeBackend, is_batched: bool
) -> Fp8MoeBackend:
    """Map standard FP8 backends to their batched variants when required."""
    if not is_batched:
        return backend
    return {
        Fp8MoeBackend.DEEPGEMM: Fp8MoeBackend.BATCHED_DEEPGEMM,
        Fp8MoeBackend.TRITON: Fp8MoeBackend.BATCHED_TRITON,
        Fp8MoeBackend.VLLM_CUTLASS: Fp8MoeBackend.BATCHED_VLLM_CUTLASS,
    }.get(backend, backend)


def _kernel_supports_refined_blocks(
    k_cls: type[mk.FusedMoEExperts],
    activation_format: mk.FusedMoEActivationFormat,
    shapes: tuple[list[int], list[int]],
    activation_key: QuantKey,
) -> bool:
    w13_shape, w2_shape = shapes
    if w13_shape != w2_shape and not k_cls._supports_asymmetric_block_shape():
        return False
    if not k_cls.activation_format().is_superset(activation_format):
        return False
    return all(
        k_cls._supports_quant_scheme(
            key, k_cls.executed_activation_key(key, activation_key)
        )
        for key in (
            create_fp8_quant_key(static=True, group_shape=GroupShape(*w13_shape)),
            create_fp8_quant_key(static=True, group_shape=GroupShape(*w2_shape)),
        )
    )


def refine_fp8_moe_block_shape(
    config: FusedMoEConfig,
    weight_block_size: list[int],
) -> tuple[list[int], list[int]] | None:
    """Compute refined (w13, w2) block shapes for block-quantized FP8 MoE
    weights whose checkpoint blocks cannot be sharded exactly across TP ranks.

    TP shards w13 along N and w2 along K, so only the sharded axis of each
    matrix needs refinement: w13 keeps block_k (e.g. [32, 128]) and w2 keeps
    block_n (e.g. [128, 32]). Each refined block divides the checkpoint block,
    so upsampling scales onto the finer grid is lossless while preserving
    block_k=128 for w13 and block_n=128 for w2.

    Returns ([w13_block_n, block_k], [block_n, w2_block_k]), or None if no
    refinement is needed or possible.
    """
    block_n, block_k = weight_block_size
    ispp = config.intermediate_size_per_partition
    if ispp % block_n == 0 and (config.tp_size == 1 or ispp % block_k == 0):
        return None
    if (
        config.hidden_dim % block_n != 0
        or config.hidden_dim % block_k != 0
        or config.intermediate_size % block_n != 0
        or config.intermediate_size % block_k != 0
    ):
        return None
    w13_block_n = math.gcd(block_n, ispp)
    w2_block_k = math.gcd(block_k, ispp)
    if w13_block_n < 32 or w2_block_k < 32:
        return None
    return [w13_block_n, block_k], [block_n, w2_block_k]


def pad_tp_shard_to_weight_blocks(
    config: FusedMoEConfig,
    weight_block_size: list[int],
) -> bool:
    """Pad the TP shard to whole checkpoint blocks, keeping scales rank-local."""
    block_n, block_k = weight_block_size
    if (
        block_n != block_k
        or config.tp_size == 1
        or config.intermediate_size_per_partition % block_n == 0
    ):
        return False
    if (
        config.intermediate_size % block_n != 0
        or config.hidden_dim % block_n != 0
        or config.ep_size != 1
        or config.is_lora_enabled
        or config.has_bias
    ):
        raise ValueError(
            f"Block-aligned FP8 TP sharding requires {block_n}-aligned "
            "global expert dimensions, pure TP, and no LoRA or "
            "expert bias."
        )
    config.tp_shard_with_padding = True
    config.intermediate_size_per_partition = round_up(
        config.intermediate_size_per_partition, block_n
    )
    return True


def resolve_fp8_moe_weight_block_shape(
    config: FusedMoEConfig,
    weight_block_size: list[int],
    activation_key: QuantKey,
    is_checkpoint_fp8_serialized: bool,
) -> tuple[
    list[int],
    list[int],
    tuple[int, int] | None,
    tuple[int, int] | None,
]:
    """Return the TP-adapted (w13, w2) block shapes and refine factors:
    refine if kernels allow, else pad to the TP shard."""
    refined = refine_fp8_moe_block_shape(config, weight_block_size)
    # A requantization source never runs FP8 kernels: a pinned backend, which may
    # not even be an FP8 one (the target's), must not choose its layout.
    if (
        is_checkpoint_fp8_serialized
        and Fp8MoEKernelOracle.maybe_skip_for_requantization_source() is None
        and (config.moe_backend != "auto" or config.activation_format.is_batched)
    ):
        if config.moe_backend != "auto":
            backend, experts_cls = _resolve_fp8_backend(config.moe_backend)
            if experts_cls is None:
                backend = _maybe_batched_fp8_backend(
                    backend, config.activation_format.is_batched
                )
            kernel_classes = (
                [experts_cls]
                if experts_cls is not None
                else backend_to_kernel_cls(backend)
            )
        else:
            kernel_classes = [
                *Fp8MoEKernelOracle.get_oot_backends().values(),
                *(
                    k_cls
                    for b in _get_priority_backends(config, None, activation_key)
                    for k_cls in backend_to_kernel_cls(b)
                ),
            ]
        can_refine = refined is not None and any(
            _kernel_supports_refined_blocks(
                k_cls, config.activation_format, refined, activation_key
            )
            for k_cls in kernel_classes
        )
        if not can_refine:
            if pad_tp_shard_to_weight_blocks(config, weight_block_size):
                logger.info_once(
                    "FP8 %s TP loading uses complete checkpoint blocks: "
                    "local allocation %d, without weight requantization.",
                    config.moe_backend,
                    config.intermediate_size_per_partition,
                )
            return weight_block_size, weight_block_size, None, None
    if refined is None:
        return weight_block_size, weight_block_size, None, None
    w13_shape, w2_shape = refined
    logger.info_once(
        "FP8 MoE block scales refined from %s to %s (w13) and %s (w2) to fit "
        "the TP-sharded intermediate size %d.",
        str(weight_block_size),
        str(w13_shape),
        str(w2_shape),
        config.intermediate_size_per_partition,
    )
    return (
        w13_shape,
        w2_shape,
        (weight_block_size[0] // w13_shape[0], weight_block_size[1] // w13_shape[1]),
        (weight_block_size[0] // w2_shape[0], weight_block_size[1] // w2_shape[1]),
    )


class Fp8MoEKernelOracle(MoEKernelOracle[Fp8MoeBackend]):
    """FP8 MoE backend selection for one deployment configuration."""

    name = "Fp8"
    placeholder_backend = Fp8MoeBackend.NONE
    oot_backend = Fp8MoeBackend.OOT

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None = None,
        activation_key: QuantKey | None = None,
        w2_weight_key: QuantKey | None = None,
    ) -> None:
        super().__init__(moe_config, weight_key, activation_key)
        self.w2_weight_key = w2_weight_key if w2_weight_key != weight_key else None

    def backend_to_kernel_cls(
        self, backend: Fp8MoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)

    def try_backend(
        self,
        backend: Fp8MoeBackend,
        kernel_classes: list[type[mk.FusedMoEExperts]] | None = None,
        activation_key: QuantKey | None = _UNSET,
        *,
        backend_name: str | None = None,
    ) -> tuple[type[mk.FusedMoEExperts] | None, list[Rejection]]:
        if self.w2_weight_key is None:
            return super().try_backend(
                backend, kernel_classes, activation_key, backend_name=backend_name
            )
        rejected: list[Rejection] = []
        act_quant_key = (
            self.activation_key if activation_key is _UNSET else activation_key
        )
        if kernel_classes is None:
            kernel_classes = self.backend_to_kernel_cls(backend)
        for kernel_cls in kernel_classes:
            if not kernel_cls._supports_asymmetric_block_shape():
                supported = False
                reason: str | None = "kernel does not support asymmetric block shapes"
            else:
                supported, reason = kernel_cls.is_supported_config(
                    kernel_cls,
                    self.moe_config,
                    self.weight_key,
                    act_quant_key,
                    self.moe_config.activation_format,
                )
                if supported:
                    supported, reason = kernel_cls.is_supported_config(
                        kernel_cls,
                        self.moe_config,
                        self.w2_weight_key,
                        act_quant_key,
                        self.moe_config.activation_format,
                    )
            if supported:
                return kernel_cls, rejected
            logger.debug_once(
                self.make_log_unsupported(backend, reason, backend_name=backend_name)
            )
            rejected.append((kernel_cls, reason))
        return None, rejected


def select_fp8_moe_backend(
    config: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
    allow_vllm_cutlass: bool = False,
    w2_weight_key: QuantKey | None = None,
) -> tuple[Fp8MoeBackend, type[mk.FusedMoEExperts] | None]:
    """Select the primary FP8 MoE backend
    Note: Shape-specific fallbacks may still occur at runtime.
    Returns `NONE` and a placeholder experts class for requantization sources.
    """
    # TODO: migrate to oracle base method.
    source = Fp8MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    # NOTE: the kernels are selected in the following order.
    AVAILABLE_BACKENDS = _get_priority_backends(config, weight_key, activation_key)

    # NOTE(rob): We need to peak into the P/F selection to determine
    # if we are using the batched or standard expert format, which
    # if not ideal. Once we unify TP + DP/EP, we can select P/F first.
    activation_format = config.activation_format
    oracle = Fp8MoEKernelOracle(
        config, weight_key, activation_key, w2_weight_key=w2_weight_key
    )

    oot_selection = oracle.select_oot_backend()
    if oot_selection is not None:
        return oot_selection

    # Handle explicit in-tree moe_backend from user.
    runner_backend = config.moe_backend
    if runner_backend != "auto":
        requested_backend = _maybe_batched_fp8_backend(
            map_fp8_backend(runner_backend), activation_format.is_batched
        )

        if (
            requested_backend
            in [
                Fp8MoeBackend.VLLM_CUTLASS,
                Fp8MoeBackend.BATCHED_VLLM_CUTLASS,
            ]
            and not allow_vllm_cutlass
        ):
            raise ValueError(
                "vLLM CUTLASS FP8 MoE backend is disabled for this configuration."
            )

        return oracle.return_or_raise(requested_backend, AVAILABLE_BACKENDS)

    # Handle explicit DeepGEMM FP8 configuration.
    if envs.is_set("VLLM_USE_DEEP_GEMM") or envs.is_set("VLLM_MOE_USE_DEEP_GEMM"):
        if not envs.VLLM_USE_DEEP_GEMM or not envs.VLLM_MOE_USE_DEEP_GEMM:
            AVAILABLE_BACKENDS.remove(Fp8MoeBackend.DEEPGEMM)
            AVAILABLE_BACKENDS.remove(Fp8MoeBackend.BATCHED_DEEPGEMM)
        else:
            backend = (
                Fp8MoeBackend.BATCHED_DEEPGEMM
                if activation_format.is_batched
                else Fp8MoeBackend.DEEPGEMM
            )
            return oracle.return_or_raise(backend, AVAILABLE_BACKENDS)
    elif (model_config := get_current_vllm_config().model_config) is not None and (
        should_auto_disable_deep_gemm(
            getattr(model_config.hf_text_config, "model_type", None)
        )
    ):
        AVAILABLE_BACKENDS.remove(Fp8MoeBackend.DEEPGEMM)
        AVAILABLE_BACKENDS.remove(Fp8MoeBackend.BATCHED_DEEPGEMM)

    # Handle explicit AITER FP8 configuration.
    if envs.is_set("VLLM_ROCM_USE_AITER") or envs.is_set("VLLM_ROCM_USE_AITER_MOE"):
        skip_aiter_moe = (
            not envs.VLLM_ROCM_USE_AITER
            or not envs.VLLM_ROCM_USE_AITER_MOE
            or rocm_aiter_ops.is_rdna_aiter_enabled()
        )
        if skip_aiter_moe:
            if Fp8MoeBackend.AITER in AVAILABLE_BACKENDS:
                AVAILABLE_BACKENDS.remove(Fp8MoeBackend.AITER)
        elif envs.is_set("VLLM_ROCM_USE_AITER_MOE"):
            backend = Fp8MoeBackend.AITER
            return oracle.return_or_raise(backend, AVAILABLE_BACKENDS)

    if not allow_vllm_cutlass:
        AVAILABLE_BACKENDS.remove(Fp8MoeBackend.VLLM_CUTLASS)
        AVAILABLE_BACKENDS.remove(Fp8MoeBackend.BATCHED_VLLM_CUTLASS)

    # Select kernels in order of backend.
    for backend in AVAILABLE_BACKENDS:
        kernel_cls, _ = oracle.try_backend(backend)
        if kernel_cls is not None:
            logger.debug_once(oracle.make_log_backend(backend, AVAILABLE_BACKENDS))
            return backend, kernel_cls

    # Out-of-tree platforms without a supported backend (see
    # `Platform.get_moe_backends`) still get `NONE`.
    if current_platform.is_cuda() or current_platform.is_rocm():
        raise NotImplementedError(
            "No FP8 MoE backend supports the deployment configuration."
        )

    return Fp8MoeBackend.NONE, None


def convert_to_fp8_moe_kernel_format(
    experts_cls: type[mk.FusedMoEExperts] | None,
    layer: RoutedExperts,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_input_scale: torch.Tensor | None,
    w2_input_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert loaded FP8 MoE weights to the selected experts' layout."""
    if experts_cls is None:
        raise ValueError("No FP8 MoE experts were selected for weight conversion.")
    prepare = getattr(experts_cls, "prepare_fp8_weights", None)
    if prepare is None:
        return w13, w2, w13_scale, w2_scale
    return prepare(layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale)


def make_fp8_moe_quant_config(
    fp8_backend: Fp8MoeBackend,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    w2_block_shape: list[int] | None = None,
    per_act_token_quant: bool = False,
    per_out_ch_quant: bool = False,
    swiglu_limit: float | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    layer: torch.nn.Module | None = None,
) -> FusedMoEQuantConfig:
    """Create FusedMoEQuantConfig for the specified FP8 Backend.
    The FusedMoEQuantConfig holds the scales that are used
    at runtime by the Modular Kernel abstraction.

    Note that certain kernels (e.g. Flashinfer CUTLASS) need
    special Quant configs to handle non-standard inputs to
    their kernel interfaces.

    In a future PR, we will have this function should be
    a method of the modular kernel itself.
    """
    if fp8_backend == Fp8MoeBackend.CPU_W8A8:
        return fp8_w8a8_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            block_shape=block_shape,
        )

    # MARLIN and CPU (W8A16) are mixed precision W8A16 configs.
    if fp8_backend == Fp8MoeBackend.MARLIN or fp8_backend == Fp8MoeBackend.CPU:
        return fp8_w8a16_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            block_shape=block_shape,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    elif fp8_backend == Fp8MoeBackend.HUMMING:
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.quantization.utils.humming import (
            get_humming_moe_quant_config,
        )

        assert isinstance(layer, RoutedExperts)
        return get_humming_moe_quant_config(
            layer,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )

    # Flashinfer CUTLASS or HPC per-tensor uses single dq scale
    # (alpha = w_scale * a_scale) and inverse a2 scale.
    if (
        fp8_backend in [Fp8MoeBackend.FLASHINFER_CUTLASS, Fp8MoeBackend.HPC]
        and block_shape is None
    ):
        assert a1_scale is not None and a2_scale is not None
        g1_alphas = w1_scale * a1_scale
        g2_alphas = w2_scale * a2_scale
        a1_gscale = 1.0 / a1_scale
        a2_gscale = 1.0 / a2_scale
        if layer is not None:
            replace_parameter(layer, "g1_alphas", g1_alphas)
            replace_parameter(layer, "g2_alphas", g2_alphas)
            g1_alphas = layer.g1_alphas
            g2_alphas = layer.g2_alphas
            a1_gscale = refill_derived(layer, "_a1_gscale", a1_gscale)
            a2_gscale = refill_derived(layer, "_a2_gscale", a2_gscale)
        return fp8_w8a8_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            a1_gscale=a1_gscale,
            a2_gscale=a2_gscale,
            g1_alphas=g1_alphas,
            g2_alphas=g2_alphas,
            gemm1_clamp_limit=swiglu_limit,
        )
    # MXFP8 (block [1, 32]) dispatches to the mxfp8 activation quant. Scales are
    # the non-swizzled (num_tokens, hidden_dim // 32) uint8 UE8M0 layout for all
    # backends; the DeepGEMM expert permute repacks them for the grouped GEMM.
    if block_shape == [1, 32]:
        return FusedMoEQuantConfig.make(
            "mxfp8",
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            is_scale_swizzled=False,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=swiglu_limit,
        )

    # All other backends use normal config.
    return fp8_w8a8_moe_quant_config(
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w2_block_shape=w2_block_shape,
        per_act_token_quant=per_act_token_quant,
        per_out_ch_quant=per_out_ch_quant,
        # TRTLLM fp8-block consumes activation scales as [K/128, M]; emit them
        # transposed from the quant kernel instead of copying afterwards.
        is_scale_transposed=(
            fp8_backend == Fp8MoeBackend.FLASHINFER_TRTLLM and block_shape == [128, 128]
        ),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=swiglu_limit,
    )


def make_fp8_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    fp8_backend: Fp8MoeBackend,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> mk.FusedMoEKernel:
    expert_input_alignment = 1
    if fp8_backend == Fp8MoeBackend.DEEPGEMM:
        from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout

        expert_input_alignment = get_mk_alignment_for_contiguous_layout()[0]

    return make_moe_kernel(
        moe_quant_config,
        moe_config,
        experts_cls,
        routing_tables,
        prepare_finalize_kwargs={
            # CUTLASS block-FP8 experts quantize inside the kernel, so all2all
            # carries BF16/FP16 activations rather than FP8 values and scales.
            "input_dtype": (
                moe_config.in_dtype
                if fp8_backend == Fp8MoeBackend.FLASHINFER_CUTLASS
                and moe_quant_config.is_block_quantized
                else None
            ),
            "expert_input_alignment": expert_input_alignment,
        },
    )
