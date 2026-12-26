# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from enum import Enum
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.config.kernel import MoEBackend
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    nvfp4_moe_quant_config,
    nvfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.base import (
    MoEKernelOracle,
    make_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.utils.b12x_moe import (
    prepare_nvfp4_moe_layer_for_b12x,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    nvfp4_swizzled_scale_to_cutedsl_mma_view,
    prepare_nvfp4_moe_layer_for_fi_or_cutlass,
    prepare_nvfp4_moe_layer_for_flashinfer_cutedsl,
)
from vllm.model_executor.layers.quantization.utils.humming import prioritize_humming
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_nvfp4_moe_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    kE2M1ToFloat_handle,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4DynamicToken,
)
from vllm.model_executor.utils import move_parameter, refill_derived

logger = init_logger(__name__)


class NvFp4MoeBackend(Enum):
    B12X = "B12X"
    FLASHINFER_TRTLLM = "FLASHINFER_TRTLLM"
    FLASHINFER_CUTLASS = "FLASHINFER_CUTLASS"
    FLASHINFER_CUTEDSL = "FLASHINFER_CUTEDSL"
    FLASHINFER_CUTEDSL_BATCHED = "FLASHINFER_CUTEDSL_BATCHED"
    FLASHINFER_B12X = "FLASHINFER_B12X"
    VLLM_CUTLASS = "VLLM_CUTLASS"
    MARLIN = "MARLIN"
    HUMMING = "HUMMING"
    EMULATION = "EMULATION"
    FLASHINFER_MOE_EP_CUTEDSL = "FLASHINFER_MOE_EP_CUTEDSL"
    # No compute backend: requantization sources only dequantize weights.
    NONE = "NONE"


# Backends whose experts quantize the MoE input themselves, with one scale per
# token. ``make_nvfp4_moe_kernel`` only hands ``per_token_activation`` to these.
PER_TOKEN_NVFP4_MOE_BACKENDS = frozenset(
    {
        NvFp4MoeBackend.EMULATION,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
    }
)

FLASHINFER_NVFP4_MOE_BACKENDS = [
    NvFp4MoeBackend.FLASHINFER_TRTLLM,
    NvFp4MoeBackend.FLASHINFER_CUTLASS,
    NvFp4MoeBackend.FLASHINFER_CUTEDSL,
    NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED,
    NvFp4MoeBackend.FLASHINFER_B12X,
]


def is_global_sf_supported_for_nvfp4_backend(backend: NvFp4MoeBackend) -> bool:
    # Checks whether `backend` supports quantizing with scaling factors
    # of all experts in Expert Parallel Mode when all experts are not
    # on the same rank.

    return backend in FLASHINFER_NVFP4_MOE_BACKENDS


def backend_to_kernel_cls(
    backend: NvFp4MoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    if backend == NvFp4MoeBackend.B12X:
        from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

        return [B12xExperts]

    elif backend == NvFp4MoeBackend.FLASHINFER_TRTLLM:
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
            TrtLlmNvFp4ExpertsModular,
            TrtLlmNvFp4ExpertsMonolithic,
        )

        # NOTE: prefer Monolthic > Modular, so return Monolithic first.
        return [
            TrtLlmNvFp4ExpertsMonolithic,
            TrtLlmNvFp4ExpertsModular,
        ]

    elif backend == NvFp4MoeBackend.FLASHINFER_CUTLASS:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (  # noqa: E501
            FlashInferExperts,
        )

        return [FlashInferExperts]

    elif backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe import (  # noqa: E501
            FlashInferCuteDSLExperts,
        )

        return [FlashInferCuteDSLExperts]

    elif backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_batched_moe import (  # noqa: E501
            FlashInferCuteDSLBatchedExperts,
        )

        return [FlashInferCuteDSLBatchedExperts]

    elif backend == NvFp4MoeBackend.FLASHINFER_B12X:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe import (  # noqa: E501
            FlashInferB12xExperts,
        )

        return [FlashInferB12xExperts]

    elif backend == NvFp4MoeBackend.VLLM_CUTLASS:
        from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
            CutlassExpertsFp4,
        )

        return [CutlassExpertsFp4]

    elif backend == NvFp4MoeBackend.MARLIN:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )

        return [MarlinExperts]
    elif backend == NvFp4MoeBackend.HUMMING:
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
    elif backend == NvFp4MoeBackend.EMULATION:
        from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
            Nvfp4QuantizationEmulationTritonExperts,
        )

        return [Nvfp4QuantizationEmulationTritonExperts]
    elif backend == NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (  # noqa: E501
            FlashInferMoeEpExperts,
        )

        return [FlashInferMoeEpExperts]
    else:
        raise ValueError(f"Unknown NvFP4 MoE backend: {backend.value}")


def map_nvfp4_backend(runner_backend: MoEBackend) -> NvFp4MoeBackend:
    """Map user's MoEBackend to NvFp4MoeBackend."""
    mapping = {
        "b12x": NvFp4MoeBackend.B12X,
        "cutlass": NvFp4MoeBackend.VLLM_CUTLASS,
        "flashinfer_trtllm": NvFp4MoeBackend.FLASHINFER_TRTLLM,
        "flashinfer_cutlass": NvFp4MoeBackend.FLASHINFER_CUTLASS,
        "flashinfer_cutedsl": NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        "flashinfer_moe_ep_cutedsl": NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        "flashinfer_b12x": NvFp4MoeBackend.FLASHINFER_B12X,
        "marlin": NvFp4MoeBackend.MARLIN,
        "humming": NvFp4MoeBackend.HUMMING,
        "emulation": NvFp4MoeBackend.EMULATION,
    }
    if backend := mapping.get(runner_backend):
        return backend
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for NvFP4 MoE. "
        f"Expected one of {list(mapping.keys())}."
    )


def _use_a16(backend: NvFp4MoeBackend, checkpoint_uses_a16: bool) -> bool:
    return checkpoint_uses_a16 or (
        backend == NvFp4MoeBackend.B12X and envs.VLLM_B12X_MOE_FP4_FORCE_A16
    )


class NvFp4MoEKernelOracle(MoEKernelOracle[NvFp4MoeBackend]):
    """NVFP4 MoE backend selection for one deployment configuration."""

    name = "NvFp4"
    placeholder_backend = NvFp4MoeBackend.NONE

    def backend_to_kernel_cls(
        self, backend: NvFp4MoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)


def nvfp4_backend_supports_csf_scales(
    backend: NvFp4MoeBackend, config: FusedMoEConfig, use_a16: bool
) -> bool:
    """Whether the backend keeps `csf` checkpoint scales compressed."""
    kernel_config = get_current_vllm_config().kernel_config
    if (
        backend != NvFp4MoeBackend.B12X
        or _use_a16(backend, use_a16)
        or not kernel_config.compressed_scales_enabled(backend_default=True)
    ):
        return False
    from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

    return B12xExperts.supports_csf_scales(config)


def select_nvfp4_moe_backend(
    config: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> tuple[NvFp4MoeBackend, type[mk.FusedMoEExperts]]:
    """Select the primary NvFP4 MoE backend
    Note: Shape-specific fallbacks may still occur at runtime.
    Returns `NONE` and a placeholder experts class for requantization sources.
    """
    # TODO: migrate to oracle base method.
    source = NvFp4MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    # NOTE: the kernels are selected in the following order.
    # FLASHINFER_B12X is intentionally excluded from auto-selection until
    # the upstream CUTLASS SM121 MMA op guard is resolved; use
    # moe_backend="flashinfer_b12x" to opt in explicitly.
    AVAILABLE_BACKENDS = [
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED,
        NvFp4MoeBackend.FLASHINFER_CUTLASS,
        NvFp4MoeBackend.VLLM_CUTLASS,
        NvFp4MoeBackend.MARLIN,
        NvFp4MoeBackend.HUMMING,
        NvFp4MoeBackend.EMULATION,
    ]
    AVAILABLE_BACKENDS = prioritize_humming(AVAILABLE_BACKENDS)
    per_token_activation = activation_key == kNvfp4DynamicToken
    if per_token_activation:
        AVAILABLE_BACKENDS = [
            b for b in AVAILABLE_BACKENDS if b in PER_TOKEN_NVFP4_MOE_BACKENDS
        ]

    NVFP4_BACKENDS_WITH_CLAMP = {
        NvFp4MoeBackend.B12X,
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        NvFp4MoeBackend.FLASHINFER_CUTLASS,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        NvFp4MoeBackend.VLLM_CUTLASS,
        NvFp4MoeBackend.MARLIN,
        NvFp4MoeBackend.EMULATION,
        NvFp4MoeBackend.HUMMING,
    }

    if config.swiglu_limit is not None:
        AVAILABLE_BACKENDS = [
            b for b in AVAILABLE_BACKENDS if b in NVFP4_BACKENDS_WITH_CLAMP
        ]

    activation_format = config.activation_format

    runner_backend = config.moe_backend
    requested_backend = (
        map_nvfp4_backend(runner_backend) if runner_backend != "auto" else None
    )
    oracle = NvFp4MoEKernelOracle(config, weight_key, activation_key)

    # Handle explicit moe_backend from user.
    if requested_backend is not None:
        # For batched activation format, use batched variant if available.
        if (
            activation_format.is_batched
            and requested_backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL
        ):
            requested_backend = NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED
        if (
            per_token_activation
            and requested_backend not in PER_TOKEN_NVFP4_MOE_BACKENDS
        ):
            raise ValueError(
                f"moe_backend={runner_backend!r} does not support per-token "
                "NVFP4 activation for this activation format."
            )
        if (
            config.swiglu_limit is not None
            and requested_backend not in NVFP4_BACKENDS_WITH_CLAMP
        ):
            raise ValueError(
                f"Model sets swiglu_limit={config.swiglu_limit}, but the "
                f"explicitly requested moe_backend={runner_backend!r} does "
                f"not apply the SwiGLU clamp. Use 'flashinfer_trtllm', "
                f"'flashinfer_cutlass', 'flashinfer_cutedsl', "
                f"'flashinfer_moe_ep_cutedsl', 'cutlass', 'b12x', 'marlin', "
                f"or 'humming' instead."
            )
        return oracle.return_or_raise(requested_backend, AVAILABLE_BACKENDS)

    # Select kernels in order of backend.
    for backend in AVAILABLE_BACKENDS:
        kernel_cls, _ = oracle.try_backend(backend)
        if kernel_cls is not None:
            logger.debug_once(oracle.make_log_backend(backend, AVAILABLE_BACKENDS))
            return backend, kernel_cls

    raise NotImplementedError(
        "No NvFp4 MoE backend supports the deployment configuration."
    )


def _is_rank_local(layer: RoutedExperts, num_rows: int) -> bool:
    """Whether a per-expert tensor with `num_rows` rows holds this rank's
    experts only."""
    return (
        num_rows != layer.global_num_experts
        and layer.expert_map_manager.expert_map is not None
    )


def describe_expert_ids(
    layer: RoutedExperts, rows: torch.Tensor, limit: int = 16
) -> str:
    """Name the experts flagged in `rows`, one flag per row of a scale tensor.

    Rows are global experts when the tensor has one per global expert; otherwise
    they are this rank's experts, mapped to global ids through the expert map.
    """
    ids = rows.nonzero(as_tuple=True)[0]
    expert_map = layer.expert_map_manager.expert_map
    if _is_rank_local(layer, rows.numel()):
        on_rank = (expert_map >= 0).nonzero(as_tuple=True)[0]
        ids = on_rank[expert_map[on_rank].argsort()][ids.to(on_rank.device)]
    ids_list = ids.tolist()
    if len(ids_list) > limit:
        return f"{ids_list[:limit]} and {len(ids_list) - limit} more"
    return str(ids_list)


def _fill_uncalibrated_rows(
    layer: RoutedExperts, name: str, scale: torch.Tensor, filled: list[str]
) -> torch.Tensor:
    """Fill the uncalibrated entries of one per-expert activation scale.

    NaN, zero and +inf mark an expert that calibration never routed tokens to:
    a ModelOpt checkpoint leaves its `input_scale` out (NaN), a compressed-tensors
    one can store `input_global_scale = 0`, which inverts to inf. A w13 row takes the
    largest calibrated entry of its own row (gate and up quantize the same input),
    a row without one the largest calibrated entry of the tensor. Returns `scale`
    itself when every entry is calibrated, else a filled copy.
    """
    rows = scale.reshape(scale.shape[0], -1)
    valid = rows.isfinite() & (rows > 0)
    if bool(valid.all()):
        return scale
    if bool((rows < 0).any()):
        raise ValueError(
            f"NVFP4 MoE layer '{layer.layer_name}' has a negative {name} "
            f"activation scale for expert ids "
            f"{describe_expert_ids(layer, (rows < 0).any(dim=1))}."
        )
    if not bool(valid.any()):
        if _is_rank_local(layer, rows.shape[0]):
            raise ValueError(
                f"NVFP4 MoE layer '{layer.layer_name}' has no calibrated {name} "
                "activation scale among this rank's experts: every entry is NaN, "
                "zero or inf for expert ids "
                f"{describe_expert_ids(layer, ~valid.any(dim=1))}."
            )
        raise ValueError(
            f"NVFP4 MoE layer '{layer.layer_name}' has no calibrated {name} "
            "activation scale: every entry is NaN, zero or inf."
        )
    row_calibrated = valid.any(dim=1, keepdim=True)
    row_max = torch.where(valid, rows, 0).amax(dim=1, keepdim=True)
    fill = torch.where(row_calibrated, row_max, rows[valid].max())
    if rows.shape[1] == 2:
        for shard, missing in zip(("gate", "up"), (~valid & row_calibrated).unbind(1)):
            if bool(missing.any()):
                filled.append(
                    f"{name} {shard} shard of expert ids "
                    f"{describe_expert_ids(layer, missing)}"
                )
    if not bool(row_calibrated.all()):
        filled.append(
            f"{name} of expert ids {describe_expert_ids(layer, ~row_calibrated[:, 0])}"
        )
    return torch.where(valid, rows, fill).reshape(scale.shape)


def _fill_uncalibrated_activation_scales(
    layer: RoutedExperts, a13_scale: torch.Tensor | None, a2_scale: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fill activation scales of experts that calibration never routed to.

    One warning per layer names the experts; VLLM_STRICT_QUANT_SCHEME refuses the
    fill instead. A negative scale, or a tensor with no calibrated entry, raises.
    Under expert parallelism without global input scales the tensors hold this
    rank's experts only, so the fill is the largest calibrated scale among this
    rank's experts.
    """
    filled: list[str] = []
    if a13_scale is not None:
        a13_scale = _fill_uncalibrated_rows(layer, "w13", a13_scale, filled)
    if a2_scale is not None:
        a2_scale = _fill_uncalibrated_rows(layer, "w2", a2_scale, filled)
    if filled and envs.VLLM_STRICT_QUANT_SCHEME:
        raise ValueError(
            f"NVFP4 MoE layer '{layer.layer_name}' has uncalibrated activation "
            f"scales (NaN, zero or inf): {'; '.join(filled)}, which "
            "VLLM_STRICT_QUANT_SCHEME=1 forbids filling."
        )
    if filled:
        scale = a13_scale if a13_scale is not None else a2_scale
        assert scale is not None
        # Once per process: every weight update converts the scales again, and
        # an EP rank with rank-local scales names its own experts.
        logger.warning_once(
            "NVFP4 MoE layer '%s' has uncalibrated activation scales (NaN, zero "
            "or inf), likely experts that calibration never routed tokens to: %s. "
            "Each takes the largest calibrated scale of the same expert's w13 "
            "row, else of the same tensor%s. Set VLLM_STRICT_QUANT_SCHEME=1 to "
            "refuse such checkpoints.",
            layer.layer_name,
            "; ".join(filled),
            " among this rank's experts"
            if _is_rank_local(layer, scale.shape[0])
            else "",
            scope="process",
        )
    return a13_scale, a2_scale


def convert_to_nvfp4_moe_kernel_format(
    nvfp4_backend: NvFp4MoeBackend,
    layer: RoutedExperts,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    a13_scale: torch.Tensor | None,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    a2_scale: torch.Tensor | None,
    is_act_and_mul: bool,
    use_a16: bool = False,
    trtllm_hidden_alignment: int = 256,
    csf_scales: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    use_a16 = _use_a16(nvfp4_backend, use_a16)

    # Only the branches whose kernels read the activation scales fill them, except
    # FLASHINFER_MOE_EP_CUTEDSL, which checks them itself on SM107.
    def fill_activation_scales(
        a13: torch.Tensor | None, a2: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if use_a16:
            return a13, a2
        return _fill_uncalibrated_activation_scales(layer, a13, a2)

    if nvfp4_backend == NvFp4MoeBackend.B12X:
        if a13_scale is None or a2_scale is None:
            if not use_a16:
                raise ValueError("b12x NVFP4 MoE requires activation scales")
            num_experts = w13.shape[0]
            a13_scale = torch.ones(num_experts, dtype=torch.float32, device=w13.device)
            a2_scale = torch.ones(num_experts, dtype=torch.float32, device=w2.device)
        else:
            a13_scale, a2_scale = fill_activation_scales(a13_scale, a2_scale)
        (
            w13,
            w13_scale,
            w13_scale_2,
            a13_scale,
            w2,
            w2_scale,
            w2_scale_2,
            a2_scale,
        ) = prepare_nvfp4_moe_layer_for_b12x(
            w13=w13,
            w13_scale=w13_scale,
            w13_scale_2=w13_scale_2,
            a13_scale=a13_scale,
            w2=w2,
            w2_scale=w2_scale,
            w2_scale_2=w2_scale_2,
            a2_scale=a2_scale,
            is_act_and_mul=is_act_and_mul,
            # Direct reload writes checkpoint half order at the original
            # address. Normalize on each load, before the provider sees it.
            reorder_w13=True,
        )
    elif nvfp4_backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL:
        a13_scale, a2_scale = fill_activation_scales(a13_scale, a2_scale)
        (
            w13,
            w13_scale,
            w13_scale_2,
            a13_scale,
            w2,
            w2_scale,
            w2_scale_2,
            a2_scale,
        ) = prepare_nvfp4_moe_layer_for_flashinfer_cutedsl(
            layer=layer,
            w13=w13,
            w13_scale=w13_scale,
            w13_scale_2=w13_scale_2,
            a13_scale=a13_scale,
            w2=w2,
            w2_scale=w2_scale,
            w2_scale_2=w2_scale_2,
            a2_scale=a2_scale,
        )
    elif (
        nvfp4_backend in FLASHINFER_NVFP4_MOE_BACKENDS
        or nvfp4_backend == NvFp4MoeBackend.VLLM_CUTLASS
    ):
        # FLASHINFER_B12X experts quantize their activations themselves.
        if nvfp4_backend != NvFp4MoeBackend.FLASHINFER_B12X:
            a13_scale, a2_scale = fill_activation_scales(a13_scale, a2_scale)
        (
            w13,
            w13_scale,
            w13_scale_2,
            a13_scale,
            w2,
            w2_scale,
            w2_scale_2,
            a2_scale,
        ) = prepare_nvfp4_moe_layer_for_fi_or_cutlass(
            backend=nvfp4_backend,
            layer=layer,
            w13=w13,
            w13_scale=w13_scale,
            w13_scale_2=w13_scale_2,
            a13_scale=a13_scale,
            w2=w2,
            w2_scale=w2_scale,
            w2_scale_2=w2_scale_2,
            a2_scale=a2_scale,
            is_act_and_mul=is_act_and_mul,
            trtllm_hidden_alignment=trtllm_hidden_alignment,
        )
    elif nvfp4_backend == NvFp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
        )

        # Discriminate the source checkpoint layout by its global-scale param:
        # compressed-tensors uses *_weight_global_scale, modelopt *_weight_scale_2.
        # The logical schema is identical (nvfp4 group-16); only the on-layer
        # param names differ. TODO: normalize both methods to a single canonical
        # layout upstream so the oracle needs neither the probe nor the re-alias.
        if hasattr(layer, "w13_weight_global_scale"):
            quant_config = {
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "type": "float",
                "num_bits": 4,
                "strategy": "group",
                "group_size": 16,
            }
            # CT pack-quantized reads `weight_packed`; the method aliased it as
            # `weight`. Make the loaded `*_weight_packed` name the runtime one.
            move_parameter(layer, "w13_weight", "w13_weight_packed")
            move_parameter(layer, "w2_weight", "w2_weight_packed")
        else:
            quant_config = {"quant_method": "modelopt", "quant_algo": "nvfp4"}

        convert_to_humming_moe_kernel_format(layer, quant_config=quant_config)
        a13_scale = None
        a2_scale = None
        w13 = layer.w13_weight
        w13_scale = layer.w13_weight_scale
        w13_scale_2 = getattr(layer, "w13_weight_scale_2", None)
        w2 = layer.w2_weight
        w2_scale = layer.w2_weight_scale
        w2_scale_2 = getattr(layer, "w2_weight_scale_2", None)
    elif nvfp4_backend == NvFp4MoeBackend.MARLIN:
        a13_scale = None
        a2_scale = None
        (
            w13,
            w13_scale,
            w13_scale_2,
            w2,
            w2_scale,
            w2_scale_2,
        ) = prepare_nvfp4_moe_layer_for_marlin(
            layer=layer,
            w13=w13,
            w13_scale=w13_scale,
            w13_scale_2=w13_scale_2,
            w2=w2,
            w2_scale=w2_scale,
            w2_scale_2=w2_scale_2,
            is_act_and_mul=is_act_and_mul,
        )
    elif nvfp4_backend == NvFp4MoeBackend.EMULATION:
        # Move the E2M1 lookup table to the device now, because
        # `.to(device)` is not allowed during CUDA graph capture.
        kE2M1ToFloat_handle.val = kE2M1ToFloat_handle.val.to(w13.device)

        if a13_scale is None or a2_scale is None:
            raise ValueError(
                "Activation global scales should not be None, got"
                f" a13_scale={a13_scale}, a2_scale={a2_scale}"
            )
        a13_scale, a2_scale = fill_activation_scales(a13_scale, a2_scale)
        assert a13_scale is not None and a2_scale is not None

        if torch.unique(a13_scale).numel() != 1 or torch.unique(a2_scale).numel() != 1:
            logger.warning_once(
                "In NVFP4 linear, the activation global scale for inputs are different"
                " for MOE w13 (gate_up_proj) layer or MOE w2 (down_proj). Using"
                " a13_scale = a13_scale.max() and a2_scale = a2_scale.max()."
            )

        # 1. We take the max following e.g. quantization/utils/flashinfer_fp4_moe.py.
        # 2. moe_kernel_quantize_input -> ref_nvfp4_quant_dequant
        # use the inverse scale directly (large global scale).
        # NOTE: Before this point, `a13_scale` and `a2_scale` are such that:
        # `FP8_MAX = activation[expert_id].abs().max() * global_scale[expert_id]`,
        # and `global_scale[expert_id]` are small (~1e-4).
        # Taking the largest global scale likely results in overflowing the FP8 range
        # for other experts - other selection strategies may be used.
        a13_scale = 1.0 / a13_scale.max().to(torch.float32)
        a2_scale = 1.0 / a2_scale.max().to(torch.float32)
    elif nvfp4_backend == NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL:
        # The megakernel transforms the checkpoint tensors itself at init.
        pass
    else:
        raise ValueError(f"Unknown NvFp4 backend for MoE: {nvfp4_backend}")

    return (
        w13,
        w13_scale,
        w13_scale_2,
        a13_scale,
        w2,
        w2_scale,
        w2_scale_2,
        a2_scale,
    )


def make_nvfp4_moe_quant_config(
    backend: NvFp4MoeBackend,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    w2_scale_2: torch.Tensor,
    a13_scale: torch.Tensor,
    a2_scale: torch.Tensor,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    layer: torch.nn.Module | None = None,
    use_a16: bool = False,
) -> FusedMoEQuantConfig:
    use_a16 = _use_a16(backend, use_a16)
    if backend == NvFp4MoeBackend.HUMMING:
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.quantization.utils.humming import (
            get_humming_moe_quant_config,
        )

        assert isinstance(layer, RoutedExperts)
        return get_humming_moe_quant_config(
            layer,
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            gemm1_clamp_limit=swiglu_limit,
        )
    elif backend == NvFp4MoeBackend.MARLIN or (
        backend == NvFp4MoeBackend.B12X and use_a16
    ):
        return nvfp4_w4a16_moe_quant_config(
            g1_alphas=w13_scale_2,
            g2_alphas=w2_scale_2,
            w1_scale=w13_scale,
            w2_scale=w2_scale,
            gemm1_alpha=swiglu_alpha,
            gemm1_beta=swiglu_beta,
            gemm1_clamp_limit=swiglu_limit,
        )
    elif backend == NvFp4MoeBackend.EMULATION:
        return nvfp4_moe_quant_config(
            g1_alphas=w13_scale_2,
            g2_alphas=w2_scale_2,
            a1_gscale=a13_scale,
            a2_gscale=a2_scale,
            w1_scale=w13_scale,
            w2_scale=w2_scale,
            gemm1_alpha=swiglu_alpha,
            gemm1_beta=swiglu_beta,
            gemm1_clamp_limit=swiglu_limit,
        )

    if backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL:
        w13_scale = nvfp4_swizzled_scale_to_cutedsl_mma_view(w13_scale)
        w2_scale = nvfp4_swizzled_scale_to_cutedsl_mma_view(w2_scale)

    a1_gscale = 1.0 / a13_scale
    a2_gscale = 1.0 / a2_scale
    if layer is not None:
        a1_gscale = refill_derived(layer, "_a1_gscale", a1_gscale)
        a2_gscale = refill_derived(layer, "_a2_gscale", a2_gscale)

    # Pass w13_scale_2 / w2_scale_2 directly as g1/g2_alphas.
    # The expert's process_weights_after_loading will fuse activation
    # scales in-place. Since the quant config references the same tensor
    # as the registered parameter, EPLB rearrangement stays in sync.
    return nvfp4_moe_quant_config(
        g1_alphas=w13_scale_2,
        g2_alphas=w2_scale_2,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        # NOTE(rob): this is a hack until the MoE kernels
        # create their own quant configs. TRTLLM kernel
        # does not accept swizzled input quant scales.
        is_scale_swizzled=(
            backend
            not in (
                NvFp4MoeBackend.FLASHINFER_TRTLLM,
                NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            )
        ),
        gemm1_alpha=swiglu_alpha,
        gemm1_beta=swiglu_beta,
        gemm1_clamp_limit=swiglu_limit,
    )


def make_nvfp4_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    backend: NvFp4MoeBackend,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    per_token_activation: bool = False,
    csf_scales: bool = False,
) -> mk.FusedMoEKernel:
    # Marlin consumes A16 and must not receive per-token A4 metadata.
    if backend == NvFp4MoeBackend.MARLIN and moe_quant_config.use_nvfp4_w4a16:
        per_token_activation = False

    extra_kwargs: dict[str, Any] = {}
    if per_token_activation:
        # Prepare dispatched the input unquantized, so an expert that does
        # not quantize it itself would read garbage. The backend selection
        # does not catch this: several NVFP4 experts match on the weight key
        # alone and accept any activation key.
        if backend not in PER_TOKEN_NVFP4_MOE_BACKENDS:
            raise ValueError(
                f"Per-token NVFP4 activation scales are not supported by "
                f"{backend.value}."
            )
        extra_kwargs["per_token_activation"] = True
    if csf_scales:
        extra_kwargs["csf_scales"] = True

    return make_moe_kernel(
        moe_quant_config,
        moe_config,
        experts_cls,
        routing_tables,
        prepare_finalize_kwargs={
            "input_dtype": moe_config.in_dtype if per_token_activation else None
        },
        experts_kwargs=extra_kwargs,
    )
