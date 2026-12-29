# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from enum import Enum
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.config.kernel import MoEBackend
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.oracle.base import (
    MoEKernelOracle,
    make_moe_kernel,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    align_moe_weights_for_fi,
    convert_moe_weights_to_flashinfer_trtllm_block_layout,
    interleave_w13_up_gate_for_flashinfer_cutedsl_sm90,
    swap_w13_to_w31,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

logger = init_logger(__name__)


class UnquantizedMoeBackend(Enum):
    FLASHINFER_TRTLLM = "FlashInfer TRTLLM"
    FLASHINFER_CUTLASS = "FlashInfer CUTLASS"
    FLASHINFER_CUTEDSL = "FlashInfer CuTeDSL"
    FLASHINFER_BATCH_INVARIANT = "FlashInfer batch-invariant"
    AITER = "ROCm AITER"
    TRITON = "TRITON"
    BATCHED_TRITON = "BATCHED_TRITON"
    MOONEP = "MOONEP"
    CPU = "CPU"
    XPU = "XPU"
    TPU = "TPU"
    OOT = "OOT"
    # No compute backend: requantization sources only dequantize weights.
    NONE = "NONE"

    @property
    def keeps_checkpoint_layout(self) -> bool:
        """Whether loaded experts hold checkpoint values at checkpoint
        positions, so that a weight loader can update them in place."""
        return self in (
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
            UnquantizedMoeBackend.TPU,
        )


def _get_priority_backends(moe_config: FusedMoEConfig) -> list[UnquantizedMoeBackend]:
    """Get available backends in priority order based on platform and config.

    This function can be extended to become more complex as needed.
    """

    def _move_to_back(
        backends: list[UnquantizedMoeBackend],
        backend: UnquantizedMoeBackend,
    ) -> None:
        backends.append(backends.pop(backends.index(backend)))

    if current_platform.is_rocm():
        _AVAILABLE_BACKENDS = [
            UnquantizedMoeBackend.AITER,
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
        ]
    elif current_platform.is_cuda():
        _AVAILABLE_BACKENDS = [
            UnquantizedMoeBackend.FLASHINFER_TRTLLM,
            UnquantizedMoeBackend.FLASHINFER_CUTLASS,
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
        ]

        # On Hopper (SM90), prefer the FlashInfer CuTe-DSL kernels. The other
        # FlashInfer unquantized MoE kernels are slower than Triton there.
        if current_platform.is_device_capability_family(90):
            _AVAILABLE_BACKENDS.insert(0, UnquantizedMoeBackend.FLASHINFER_CUTEDSL)
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_TRTLLM)
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_CUTLASS)

        # HACK: Qwen3.5 has crash with FLASHINFER_CUTLASS BF16 if DEP.
        # Updating the oracle querying logic is out of the scope of this
        # PR. Need to fix the kernel or update structure in follow up.
        if moe_config.moe_parallel_config.dp_size > 1:
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_CUTLASS)

        # HACK: unquantized FlashInfer aliases SWIGLUOAI to plain Swiglu
        # (swiglu_alpha/limit only set on the MXFP4 branch). Route to
        # Triton's swigluoai_and_mul until that's plumbed through. Same
        # demotion pattern as the Qwen3.5/dp_size hack above.
        if moe_config.activation == MoEActivation.SWIGLUOAI:
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_TRTLLM)
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_CUTLASS)

    elif current_platform.is_xpu():
        # XPUExperts does not support batch invariance; TRITON is kept as a
        # fallback so VLLM_BATCH_INVARIANT=1 still resolves to a valid
        # (batch-invariant) backend on XPU.
        #
        # XPUExperts cannot consume the batched activation format, so prefer
        # BATCHED_TRITON when the dispatch emits it.
        if moe_config.use_batched_activation_format:
            _AVAILABLE_BACKENDS = [
                UnquantizedMoeBackend.BATCHED_TRITON,
                UnquantizedMoeBackend.XPU,
            ]
        else:
            _AVAILABLE_BACKENDS = [
                UnquantizedMoeBackend.XPU,
                UnquantizedMoeBackend.TRITON,
            ]
    elif current_platform.is_cpu():
        _AVAILABLE_BACKENDS = [UnquantizedMoeBackend.CPU]
    return _AVAILABLE_BACKENDS


def backend_to_kernel_cls(
    backend: UnquantizedMoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    if backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM:
        from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
            TrtLlmBf16ExpertsModular,
            TrtLlmBf16ExpertsMonolithic,
        )

        return [TrtLlmBf16ExpertsMonolithic, TrtLlmBf16ExpertsModular]

    elif backend == UnquantizedMoeBackend.FLASHINFER_CUTLASS:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (  # noqa: E501
            FlashInferExperts,
        )

        return [FlashInferExperts]

    elif backend == UnquantizedMoeBackend.FLASHINFER_CUTEDSL:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (  # noqa: E501
            FlashInferCuteDSLSm90Experts,
        )

        return [FlashInferCuteDSLSm90Experts]

    elif backend == UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_batch_invariant_moe import (  # noqa: E501
            FlashInferBatchInvariantExperts,
        )

        return [FlashInferBatchInvariantExperts]

    elif backend == UnquantizedMoeBackend.AITER:
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            AiterUnquantizedExperts,
        )

        return [AiterUnquantizedExperts]

    elif backend == UnquantizedMoeBackend.TRITON:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )

        return [TritonExperts]

    elif backend == UnquantizedMoeBackend.BATCHED_TRITON:
        from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
            BatchedTritonExperts,
        )

        return [BatchedTritonExperts]

    elif backend == UnquantizedMoeBackend.MOONEP:
        from vllm.model_executor.layers.fused_moe.experts.moonep_experts import (
            MoonEPExperts,
        )

        return [MoonEPExperts]

    elif backend == UnquantizedMoeBackend.XPU:
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExperts

        return [XPUExperts]

    elif backend == UnquantizedMoeBackend.CPU:
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            ArmCPUUnquantizedExperts,
            CPUUnquantizedExperts,
            PowerCPUUnquantizedExperts,
            X86CPUUnquantizedExperts,
        )

        # Prefer architecture-specific kernels before the portable vector path.
        return [
            X86CPUUnquantizedExperts,
            ArmCPUUnquantizedExperts,
            PowerCPUUnquantizedExperts,
            CPUUnquantizedExperts,
        ]

    else:
        raise ValueError(f"Unknown unquantized MoE backend: {backend.value}")


def map_unquantized_backend(runner_backend: MoEBackend) -> UnquantizedMoeBackend:
    """Map user's MoEBackend to UnquantizedMoeBackend."""
    mapping = {
        "triton": UnquantizedMoeBackend.TRITON,
        "batched_triton": UnquantizedMoeBackend.BATCHED_TRITON,
        "flashinfer_trtllm": UnquantizedMoeBackend.FLASHINFER_TRTLLM,
        "flashinfer_cutlass": UnquantizedMoeBackend.FLASHINFER_CUTLASS,
        "flashinfer_cutedsl": UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
        "flashinfer_batch_invariant": UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT,
        "aiter": UnquantizedMoeBackend.AITER,
    }
    if backend := mapping.get(runner_backend):
        return backend
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for unquantized MoE. "
        f"Expected one of {list(mapping.keys())}."
    )


def _skip_for_sparse_updates(backend: UnquantizedMoeBackend) -> bool:
    """Whether selection must pass over `backend` because it repacks the expert
    weights that sparse NCCL updates patch in place."""
    vllm_config = get_current_vllm_config_or_none()
    transfer = vllm_config.weight_transfer_config if vllm_config is not None else None
    if (
        transfer is None
        or transfer.backend != "sparse_nccl"
        or backend.keeps_checkpoint_layout
    ):
        return False
    logger.info_once(
        "Not using the %s MoE backend: it repacks expert weights, which "
        "sparse_nccl weight updates patch in place.",
        backend.value,
    )
    return True


def _trtllm_bf16_lora_supported(moe_config: FusedMoEConfig) -> bool:
    """Gate for routing LoRA-enabled BF16 MoE to the FlashInfer TRT-LLM
    gemm1_lora_delta path (PR #3153).
    """
    from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
        TrtLlmBf16LoRAExperts,
    )

    # LoRA path returns before the oracle loop; reuse is_supported_config here.
    supported, _ = TrtLlmBf16LoRAExperts.is_supported_config(
        TrtLlmBf16LoRAExperts,
        moe_config,
        None,
        None,
        mk.FusedMoEActivationFormat.Standard,
    )
    if not supported:
        return False
    # The flashinfer trtllm fused-MoE kernel requires the per-partition
    # intermediate size to be a multiple of 128. Plain TP shards the MoE
    # intermediate dim (e.g. 768 -> 192 at tp=4), which would crash the kernel
    # at runtime; fall back to Triton in that case.
    return moe_config.intermediate_size_per_partition % 128 == 0


def select_unquantized_moe_backend(
    moe_config: FusedMoEConfig,
) -> tuple[UnquantizedMoeBackend, type[mk.FusedMoEExperts] | None]:
    """Select the primary Unquantized MoE backend.
    Note: Shape-specific fallbacks may still occur at runtime.
    Returns `NONE` and a placeholder experts class when an online method
    replaces the unquantized one.
    """
    # TODO: migrate to oracle base method.
    source = UnquantizedMoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    if current_platform.is_tpu():
        return UnquantizedMoeBackend.TPU, None

    if current_platform.is_out_of_tree():
        return UnquantizedMoeBackend.OOT, None

    if moe_config.is_lora_enabled:
        # The Punica path is token-major: it re-aligns `topk_ids` per adapter
        # and needs the token->LoRA mapping for the tokens this rank owns,
        # which only the Standard-format DP/EP prepare/finalize forwards after
        # dispatch (NaiveDPEPPrepareAndFinalize.set_lora_context). No
        # BatchedExperts implementation supports LoRA at all.
        if moe_config.activation_format != mk.FusedMoEActivationFormat.Standard:
            raise ValueError(
                "MoE LoRA requires a Standard activation layout, but this "
                "deployment produces "
                f"'{moe_config.activation_format.value[0]}' "
                "(all2all_backend="
                f"'{moe_config.moe_parallel_config.all2all_backend}', "
                f"moe_backend='{moe_config.moe_backend}'). Disable LoRA or "
                "select a backend that produces the Standard layout."
            )
        if _trtllm_bf16_lora_supported(moe_config) and not _skip_for_sparse_updates(
            UnquantizedMoeBackend.FLASHINFER_TRTLLM
        ):
            from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
                TrtLlmBf16LoRAExperts,
            )

            logger.info_once(
                "Using TrtLlmBf16LoRAExperts Unquantized MoE LoRA backend "
                "(TrtLlmBf16LoRAExperts)."
            )
            return UnquantizedMoeBackend.FLASHINFER_TRTLLM, TrtLlmBf16LoRAExperts

        # On XPU, TRITON stays the fallback (e.g. for batch invariance) and is
        # forced by --moe-backend triton.
        if current_platform.is_xpu() and moe_config.moe_backend != "triton":
            backend = UnquantizedMoeBackend.XPU
            oracle = UnquantizedMoEKernelOracle(moe_config, None, None)
            kernel_cls, _ = oracle.try_backend(backend)
            if kernel_cls is not None:
                logger.debug_once(oracle.make_log_backend(backend, is_lora=True))
                return backend, kernel_cls

        return UnquantizedMoEKernelOracle(moe_config, None, None).return_or_raise(
            UnquantizedMoeBackend.TRITON,
            [UnquantizedMoeBackend.TRITON],
            is_lora=True,
        )

    # NOTE: the kernels are selected in the following order.
    AVAILABLE_BACKENDS = _get_priority_backends(moe_config)

    # NOTE(rob): We need to peak into the P/F selection to determine
    # if we are using the batched or standard expert format, which
    # if not ideal. Once we unify TP + DP/EP, we can select P/F first.
    oracle = UnquantizedMoEKernelOracle(moe_config, None, None)

    # MoonEP owns the expert layout (expert-grouped [NvS, H] + cu_seqlens),
    # so it is not interchangeable with the token-major experts backends.
    if moe_config.moe_parallel_config.use_moonep_kernels:
        return oracle.return_or_raise(UnquantizedMoeBackend.MOONEP, AVAILABLE_BACKENDS)

    runner_backend = moe_config.moe_backend
    # 'humming', 'marlin' and the RDNA3 int4 backends are quantization-only; an
    # unquantized layer (e.g. excluded via modules_to_not_convert, or an
    # unquantized MTP draft of a quantized model) falls through to auto instead
    # of erroring.
    if runner_backend not in ["auto", "humming", "marlin", "rdna3", "rdna3_int4_int8"]:
        requested_backend = map_unquantized_backend(runner_backend)
        if (
            moe_config.activation_format.is_batched
            and requested_backend == UnquantizedMoeBackend.TRITON
        ):
            requested_backend = UnquantizedMoeBackend.BATCHED_TRITON

        return oracle.return_or_raise(requested_backend, AVAILABLE_BACKENDS)

    # Handle explicit AITER FP8 configuration.
    if envs.is_set("VLLM_ROCM_USE_AITER") or envs.is_set("VLLM_ROCM_USE_AITER_MOE"):
        # Importing vllm.platforms.rocm probes the GPU arch, so only do it on ROCm.
        aiter_moe_unsupported_arch = False
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1250

            aiter_moe_unsupported_arch = on_gfx1250()

        skip_aiter_moe = (
            not rocm_aiter_ops.is_fused_moe_enabled()
            # aiter has no unquantized (bf16/fp16) MoE kernel on gfx1250; use triton
            or aiter_moe_unsupported_arch
        )
        if skip_aiter_moe:
            if UnquantizedMoeBackend.AITER in AVAILABLE_BACKENDS:
                AVAILABLE_BACKENDS.remove(UnquantizedMoeBackend.AITER)
        else:
            backend = UnquantizedMoeBackend.AITER
            kernel_cls, rejected = oracle.try_backend(backend)
            if kernel_cls is not None:
                logger.debug_once(oracle.make_log_backend(backend, AVAILABLE_BACKENDS))
                return backend, kernel_cls
            # AITER was explicitly requested but does not support this
            # deployment configuration (e.g. a non-gated MoE activation,
            # which AiterExperts._supports_no_act_and_mul() rejects
            # unconditionally). Rather than hard-crashing at engine init,
            # warn — explicitly stating that this is falling back, and
            # which backends will be tried next — and fall back to the
            # remaining backends in priority order below.
            logger.warning_once(
                "VLLM_ROCM_USE_AITER_MOE=1 was requested, but %s "
                "Falling back to try the remaining available MoE backends: %s.",
                oracle.make_log_unsupported(
                    backend, rejected[-1][1] if rejected else None
                ),
                ", ".join(
                    b.value
                    for b in AVAILABLE_BACKENDS
                    if b != UnquantizedMoeBackend.AITER
                ),
            )
            if UnquantizedMoeBackend.AITER in AVAILABLE_BACKENDS:
                AVAILABLE_BACKENDS.remove(UnquantizedMoeBackend.AITER)

    skipped = []
    for backend in AVAILABLE_BACKENDS:
        kernel_cls, _ = oracle.try_backend(backend)
        if kernel_cls is None:
            continue
        if _skip_for_sparse_updates(backend):
            skipped.append(backend.value)
            continue
        logger.debug_once(oracle.make_log_backend(backend, AVAILABLE_BACKENDS))
        return backend, kernel_cls

    error = "No Unquantized MoE backend supports the deployment configuration."
    if skipped:
        error += (
            " sparse_nccl weight updates rule out these supported backends, which "
            f"repack expert weights: {', '.join(skipped)}."
        )
    raise NotImplementedError(error)


def aiter_moe_intermediate_alignment(intermediate: int) -> int:
    """Intermediate-size alignment required by AITER's CK 2stages MoE kernel.

    AITER dispatches on `inter_dim <= 192`: below the threshold both stages
    use 64-wide tiles, above it at least one stage uses a 128-wide tile, and
    CK's `IsSupportedArgument` rejects a size not divisible by that width.
    """
    return 64 if intermediate <= 192 else 128


def unquantized_round_up_hidden_size_and_intermediate_size(
    backend: UnquantizedMoeBackend,
    hidden_size: int,
    intermediate_size: int,
) -> tuple[int, int]:
    """Round up dimensions before allocation to satisfy the selected kernel."""
    if backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM:
        intermediate_size = round_up(intermediate_size, 128)
    elif backend == UnquantizedMoeBackend.FLASHINFER_CUTEDSL:
        intermediate_size = round_up(intermediate_size, 32)
    elif backend == UnquantizedMoeBackend.AITER:
        intermediate_size = round_up(
            intermediate_size, aiter_moe_intermediate_alignment(intermediate_size)
        )
    return hidden_size, intermediate_size


def _zero_intermediate_padding(
    moe_config: FusedMoEConfig,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> None:
    """Zero intermediate padding; reloads rewrite only the checkpoint slices."""
    unpadded = moe_config.intermediate_size_per_partition_unpadded
    assert unpadded is not None
    padded = moe_config.intermediate_size_per_partition
    if padded <= unpadded:
        return
    w13_weight[:, unpadded:padded].zero_()
    if moe_config.is_act_and_mul:
        w13_weight[:, padded + unpadded :].zero_()
    w2_weight[:, :, unpadded:].zero_()


def convert_to_unquantized_kernel_format(
    unquantized_backend: UnquantizedMoeBackend,
    moe_config: FusedMoEConfig,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    layer: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if unquantized_backend == UnquantizedMoeBackend.MOONEP:
        if layer is None:
            raise ValueError(
                "MoonEP weight conversion requires the layer module to stash "
                "the [E+B] weight layout on"
            )
        # MoonEP addresses expert weights by global [E+B] row and needs one
        # contiguous tensor per projection (gate / up / down). The layer's
        # w13_weight becomes the gate tensor and w2_weight the down tensor;
        # the up tensor and the full layout are stashed on the layer for
        # the kernel wiring in _setup_kernel.
        from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
            MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
            gather_moonep_weight_layout,
        )

        if getattr(layer, "_moonep_weight_layout", None) is not None:
            # On a reload the layer parameters were already replaced by the
            # converted [E+B] gate/down tensors, so the source-format weights
            # this conversion needs are gone (and the unregistered up
            # projection cannot be recovered from them at all). Tracked in
            # RFC #52095.
            raise NotImplementedError(
                "MoonEP does not support in-place weight reloads yet"
            )
        layout = gather_moonep_weight_layout(
            w13_weight,
            w2_weight,
            num_global_experts=moe_config.num_experts,
            num_prefetch_slots=MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
        )
        layer._moonep_weight_layout = layout
        return layout.full_gate_weight, layout.full_down_weight

    if unquantized_backend == UnquantizedMoeBackend.AITER:
        _zero_intermediate_padding(moe_config, w13_weight, w2_weight)
        w13_weight, w2_weight = rocm_aiter_ops.shuffle_weights(w13_weight, w2_weight)
        w13_weight.is_shuffled = True
        w2_weight.is_shuffled = True
        return w13_weight, w2_weight

    elif unquantized_backend == UnquantizedMoeBackend.FLASHINFER_CUTLASS:
        if moe_config.is_act_and_mul:
            # Swap halves to arrange as [w3; w1] (kernel expectation)
            # Non-gated MoE: w13 is a single projection, no need to swap.
            w13_weight = swap_w13_to_w31(w13_weight)

    elif unquantized_backend == UnquantizedMoeBackend.FLASHINFER_CUTEDSL:
        if moe_config.activation == MoEActivation.SWIGLUOAI:
            # gpt-oss interleaves the gate/up rows; unpack to `[gate; up]`.
            w13_weight = torch.cat([w13_weight[:, 0::2], w13_weight[:, 1::2]], dim=1)
        _zero_intermediate_padding(moe_config, w13_weight, w2_weight)
        if moe_config.is_act_and_mul:
            w13_weight = interleave_w13_up_gate_for_flashinfer_cutedsl_sm90(w13_weight)
        return w13_weight.contiguous(), w2_weight.contiguous()

    elif unquantized_backend == UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT:
        _zero_intermediate_padding(moe_config, w13_weight, w2_weight)
        if moe_config.is_act_and_mul:
            from flashinfer.fused_moe import BatchInvariantBf16Config, SwiGLU

            # `[w3; w1]`, then FlashInfer's gate/up interleave (it depends on
            # the gating alone).
            w13_weight = BatchInvariantBf16Config.prepare_weights(
                swap_w13_to_w31(w13_weight), w2_weight, activation=SwiGLU()
            )["w1i"]

    elif unquantized_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM:
        is_act_and_mul = moe_config.is_act_and_mul
        # Kernel requires intermediate_size_per_partition % 128 == 0 (BlockMajorK
        # weight layout uses block_k=128). Pad along the intermediate dim when
        # the model + TP split don't satisfy the constraint.
        w13_weight, w2_weight, padded_intermediate = align_moe_weights_for_fi(
            w13_weight, w2_weight, is_act_and_mul, min_alignment=128
        )
        moe_config.intermediate_size_per_partition = padded_intermediate

        _zero_intermediate_padding(moe_config, w13_weight, w2_weight)

        _cache_permute_indices: dict[torch.Size, torch.Tensor] = {}
        convert_moe_weights_to_flashinfer_trtllm_block_layout(
            _cache_permute_indices,
            w13_weight,
            w2_weight,
            is_gated_act_gemm=is_act_and_mul,
        )
        # Keep checkpoint-shaped parameters for reload/IPC. The experts create
        # BlockMajorK views at dispatch without changing the underlying storage.
        return w13_weight, w2_weight

    if (
        unquantized_backend == UnquantizedMoeBackend.TRITON
        and current_platform.is_rocm()
        and envs.VLLM_ROCM_MOE_PADDING
    ):
        # Skip .contiguous(): it would undo the ROCm MoE weight padding.
        return w13_weight, w2_weight
    return w13_weight.contiguous(), w2_weight.contiguous()


def make_unquantized_moe_kernel(
    quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    backend: UnquantizedMoeBackend,
    experts_cls: type[mk.FusedMoEExperts],
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> mk.FusedMoEKernel:
    from vllm.model_executor.layers.fused_moe.utils import (
        warn_if_moe_use_td_ineffective,
    )

    # Warn against the selected backend, not each probed candidate.
    warn_if_moe_use_td_ineffective(backend.value, is_quantized=False)

    return make_moe_kernel(
        quant_config,
        moe_config,
        experts_cls,
        routing_tables,
        experts_log="Using %s MoE backend",
    )


# ---------------------------------------------------------------------------
# Class-based view (first PR of the #37753 series; see oracle/base.py).
# Methods delegate to the module-level functions above so behaviour is
# bit-identical with pre-class code.
# ---------------------------------------------------------------------------


class UnquantizedMoEKernelOracle(MoEKernelOracle[UnquantizedMoeBackend]):
    """Class-based view of the unquantized MoE kernel oracle.

    Each method delegates to its module-level counterpart so that
    instantiating and calling this class is bit-identical to calling
    the standalone functions. Follow-up PRs may move logic from the
    module-level functions into these methods.
    """

    name = "Unquantized"
    placeholder_backend = UnquantizedMoeBackend.NONE

    def backend_enum_cls(self) -> type[UnquantizedMoeBackend]:
        return UnquantizedMoeBackend

    def get_priority_backends(
        self, moe_config: FusedMoEConfig
    ) -> list[UnquantizedMoeBackend]:
        return _get_priority_backends(moe_config)

    def backend_to_kernel_cls(
        self, backend: UnquantizedMoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)

    def map_backend(self, runner_backend: MoEBackend) -> UnquantizedMoeBackend:
        return map_unquantized_backend(runner_backend)

    def select_backend(
        self,
        moe_config: FusedMoEConfig,
        weight_key: "QuantKey | None" = None,
        activation_key: "QuantKey | None" = None,
    ) -> tuple[UnquantizedMoeBackend, type[mk.FusedMoEExperts] | None]:
        assert weight_key is None and activation_key is None, (
            "Weights and activations will never be quantized for "
            "UnquantizedMoEKernelOracle"
        )
        return select_unquantized_moe_backend(moe_config)

    def convert_to_kernel_format(
        self,
        backend: UnquantizedMoeBackend,
        moe_config: FusedMoEConfig,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        layer: torch.nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return convert_to_unquantized_kernel_format(
            backend, moe_config, w13_weight, w2_weight, layer=layer
        )

    def make_kernel(
        self,
        quant_config: FusedMoEQuantConfig,
        moe_config: FusedMoEConfig,
        backend: UnquantizedMoeBackend,
        experts_cls: type[mk.FusedMoEExperts],
        routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> mk.FusedMoEKernel:
        return make_unquantized_moe_kernel(
            quant_config, moe_config, backend, experts_cls, routing_tables
        )
