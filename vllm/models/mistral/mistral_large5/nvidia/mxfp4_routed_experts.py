# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load ML5 routed experts from BF16 or packed MXFP4; serve them as MXFP4 x MXFP8."""

from typing import Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    mxfp4_mxfp8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    Mxfp4OnlineMoEMethod,
    _quantize_mxfp4_moe_weight,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    stage_moe_weights_for_humming,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.layerwise import (
    get_layerwise_info,
    initialize_online_processing,
    record_metadata_for_reloading,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.models.mistral.mistral_large5.nvidia.flashinfer_cutedsl_mxfp4_moe import (
    FlashInferCuteDSLMxfp4Experts,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION = (
    "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
)
ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION = (
    "mistral_bf16_mxfp4_mxfp8_routed_experts"
)
PACKED_MXFP4_ROUTED_EXPERTS = "packed_mxfp4_routed_experts"


def _empty_mma_scales(scales: torch.Tensor, rows: int, blocks: int) -> torch.Tensor:
    experts = scales.shape[0]
    assert rows % 128 == 0 and blocks % 4 == 0, (
        "CuTe scale storage requires weight rows and columns aligned to 128"
    )
    physical = scales.new_empty((experts, rows // 128, blocks // 4, 32, 4, 4))
    return physical.permute(3, 4, 1, 5, 2, 0)


def _copy_linear_scales_to_mma(
    destination: torch.Tensor, source: torch.Tensor, rows: int, blocks: int
) -> None:
    experts = source.shape[0]
    if source.shape[1:] != (rows, blocks):
        padded = source.new_zeros((experts, rows, blocks))
        padded[:, : source.shape[1], : source.shape[2]].copy_(source)
        source = padded
    destination.permute(5, 2, 1, 0, 4, 3).copy_(
        source.reshape(experts, rows // 128, 4, 32, blocks // 4, 4)
    )


@torch.no_grad()
def prepare_ml5_mxfp4_routed_experts(
    layer: RoutedExperts,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> None:
    """Copy transport-format MXFP4 into already allocated CuTe buffers.

    Weights are uint8 (E, N, K/2); scales are linear E8M0 uint8 (E, N, K/32).
    CuTe scales have logical shape (32, 4, N/128, 4, K/128, E) over tiled
    storage. Only scale layout changes: FP4 codes are neither re-encoded nor
    gate/up reordered. Smaller unpadded shards are zero-padded.
    """
    pairs = (
        (
            layer.get_parameter("w13_weight"),
            layer.get_parameter("w13_weight_scale"),
            w13_weight,
            w13_weight_scale,
        ),
        (
            layer.get_parameter("w2_weight"),
            layer.get_parameter("w2_weight_scale"),
            w2_weight,
            w2_weight_scale,
        ),
    )
    assert (
        w13_weight.ndim == w2_weight.ndim == 3
        and w13_weight.shape[1] == w2_weight.shape[2] * 2
        and w2_weight.shape[1] == w13_weight.shape[2] * 2
    ), "MXFP4 transport must contain matching non-gated w1 and w2 projections"
    for destination, destination_scale, weight, scale in pairs:
        assert isinstance(destination, torch.Tensor), "Missing packed MXFP4 weight"
        assert isinstance(destination_scale, torch.Tensor), "Missing CuTe scales"
        assert weight.ndim == 3 and scale.ndim == 3, (
            "MXFP4 transport requires stacked weights and linear block scales"
        )
        assert all(
            tensor.dtype == torch.uint8
            for tensor in (destination, destination_scale, weight, scale)
        ), "MXFP4 weights and E8M0 scales must remain uint8 bytes"
        assert all(
            tensor.device == destination.device
            for tensor in (destination_scale, weight, scale)
        ), "Move transport weights and scales to the destination device first"
        experts, rows, packed_columns = destination.shape
        assert destination_scale.shape == (
            32,
            4,
            rows // 128,
            4,
            packed_columns // 64,
            experts,
        ), "Destination scales must use the CuTe 6D MMA layout"
        assert destination_scale.permute(5, 2, 4, 0, 1, 3).is_contiguous(), (
            "CuTe scales must retain contiguous expert/tile-major physical storage"
        )
        assert (
            weight.shape[0] == experts
            and weight.shape[1] <= rows
            and weight.shape[2] <= packed_columns
            and weight.shape[2] % 16 == 0
        ), "MXFP4 transport shard does not fit the allocated expert weights"
        assert scale.shape == (
            experts,
            weight.shape[1],
            weight.shape[2] // 16,
        ), "Expected one E8M0 scale per 32 unpacked weight elements"
    for destination, destination_scale, weight, scale in pairs:
        if destination.shape != weight.shape:
            destination.zero_()
        destination[:, : weight.shape[1], : weight.shape[2]].copy_(weight)
        _copy_linear_scales_to_mma(
            destination_scale, scale, destination.shape[1], destination.shape[2] // 16
        )


class MistralMxfp4Mxfp8BF16MoEMethod(OnlineMoEMethodBase):
    """BF16 layerwise loading followed by online MXFP4 encoding, or direct
    loading of checkpoints that already store packed uint8 MXFP4 bytes."""

    activation_quant_key = kMxfp8Dynamic

    def __init__(self, *, moe: FusedMoEConfig, packed: bool = False) -> None:
        super().__init__(moe)
        self.packed = packed
        self.experts_cls = FlashInferCuteDSLMxfp4Experts
        self.weight_block_size = [1, 32]
        if moe.moe_backend not in ("auto", "flashinfer_cutedsl"):
            raise ValueError("ML5 MXFP4 routed experts require the CuTe-DSL backend")
        if moe.has_bias or moe.in_dtype != torch.bfloat16:
            raise ValueError("ML5 MXFP4 routed experts require unbiased BF16 layers")
        supported, reason = self.experts_cls.is_supported_config(
            self.experts_cls,
            moe,
            kMxfp4Static,
            kMxfp8Dynamic,
            moe.activation_format,
        )
        if not supported:
            raise NotImplementedError(f"ML5 MXFP4 CuTe experts: {reason}")

    @property
    def supports_eplb(self) -> bool:
        return False

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        )
        return (
            round_up(hidden_size, 128),
            round_up(intermediate_size_per_partition, 128),
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        assert params_dtype == torch.bfloat16, "Load MXFP4 expert sources in BF16"
        assert self.moe.w13_num_shards == 1, "ML5 experts have only w1, not gate/up"
        hidden = self.moe.hidden_dim_unpadded
        intermediate = self.moe.intermediate_size_per_partition_unpadded
        assert hidden is not None and intermediate is not None, (
            "ML5 expert source dimensions must be recorded before padding"
        )
        assert hidden % 32 == 0 and intermediate % 32 == 0, (
            "MXFP4 transport shards must align to 32-element scale blocks"
        )
        if self.packed:
            self._create_packed_weights(
                layer,
                num_experts,
                hidden,
                intermediate,
                params_dtype,
                extra_weight_attrs,
            )
        else:
            super().create_weights(
                layer,
                num_experts,
                hidden,
                intermediate,
                params_dtype,
                **extra_weight_attrs,
            )
            if self.requantization_source is None:
                get_layerwise_info(layer).stage_on_cpu = True
        cast("Any", layer).weight_block_size = self.weight_block_size

    def _create_packed_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden: int,
        intermediate: int,
        params_dtype: torch.dtype,
        extra_weight_attrs: dict[str, Any],
    ) -> None:
        """Meta uint8 transport buffers: (E, N, K/2) weights, (E, N, K/32) scales."""
        module = cast("Any", layer)
        module.num_experts = num_experts
        module.orig_dtype = params_dtype
        for name, rows, columns in (
            ("w13", intermediate, hidden),
            ("w2", hidden, intermediate),
        ):
            for suffix, width in (
                ("weight", columns // 2),
                ("weight_scale", columns // 32),
            ):
                parameter = torch.nn.Parameter(
                    torch.empty(
                        num_experts, rows, width, device="meta", dtype=torch.uint8
                    ),
                    requires_grad=False,
                )
                layer.register_parameter(f"{name}_{suffix}", parameter)
                set_weight_attrs(parameter, extra_weight_attrs)
                if suffix == "weight_scale":
                    cast("Any", parameter).quant_method = "block"
        module.w13_input_scale = None
        module.w2_input_scale = None
        initialize_online_processing(layer)

    def _setup_kernel(
        self,
        layer: RoutedExperts,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
    ) -> None:
        replace_parameter(layer, "w13_weight", w13_weight)
        replace_parameter(layer, "w2_weight", w2_weight)
        replace_parameter(layer, "w13_weight_scale", w13_weight_scale)
        replace_parameter(layer, "w2_weight_scale", w2_weight_scale)
        restore_device = get_layerwise_info(layer).restore_device
        record_metadata_for_reloading(layer)
        info = get_layerwise_info(layer)
        info.restore_device = restore_device
        info.stage_on_cpu = False

        experts = w13_weight.shape[0]
        hidden = self.moe.hidden_dim
        intermediate = self.moe.intermediate_size_per_partition
        w13_shape = (experts, intermediate, hidden // 2)
        w2_shape = (experts, hidden, intermediate // 2)
        if w13_weight.shape != w13_shape:
            replace_parameter(layer, "w13_weight", w13_weight.new_empty(w13_shape))
        if w2_weight.shape != w2_shape:
            replace_parameter(layer, "w2_weight", w2_weight.new_empty(w2_shape))
        replace_parameter(
            layer,
            "w13_weight_scale",
            _empty_mma_scales(w13_weight_scale, intermediate, hidden // 32),
        )
        replace_parameter(
            layer,
            "w2_weight_scale",
            _empty_mma_scales(w2_weight_scale, hidden, intermediate // 32),
        )
        prepare_ml5_mxfp4_routed_experts(
            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare_finalize = maybe_make_prepare_finalize(
            moe=self.moe,
            quant_config=self.moe_quant_config,
            routing_tables=layer._expert_routing_tables(),
            allow_new_interface=True,
            use_monolithic=False,
        )
        assert prepare_finalize is not None, "CuTe experts need prepare/finalize"
        assert (
            prepare_finalize.activation_format == mk.FusedMoEActivationFormat.Standard
        ), "ML5 CuTe experts require Standard activation dispatch"
        self.moe_kernel = mk.FusedMoEKernel(
            prepare_finalize,
            self.experts_cls(self.moe, self.moe_quant_config),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        return mxfp4_mxfp8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            mx_alignment=128,
            is_scale_swizzled=False,
        )

    def process_weights_after_loading(  # type: ignore[override]
        self, layer: RoutedExperts
    ) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        w13, w2 = self.get_weights_for_quantization(layer)
        if w13.dtype == w2.dtype == torch.uint8:
            w13_scale: torch.Tensor = layer.get_parameter("w13_weight_scale")
            w2_scale: torch.Tensor = layer.get_parameter("w2_weight_scale")
            info = get_layerwise_info(layer)
            if info.kernel_tensors is None:
                assert self.packed, "Packed ML5 experts need a packed checkpoint"
                self._setup_kernel(
                    layer,
                    w13.detach(),
                    w2.detach(),
                    w13_scale.detach().clone(),
                    w2_scale.detach().clone(),
                )
                cast("Any", layer)._already_called_process_weights_after_loading = True
                return
            assert info.src_format == "model", (
                "Packed ML5 updates require exact-name layerwise model-format loading"
            )
            parameters, _ = info.kernel_tensors
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            ):
                parameter = parameters[name]
                assert isinstance(parameter, torch.nn.Parameter), (
                    f"Missing stable CuTe parameter {name}"
                )
                layer.register_parameter(name, parameter)
            prepare_ml5_mxfp4_routed_experts(layer, w13, w2, w13_scale, w2_scale)
            cast("Any", layer)._already_called_process_weights_after_loading = True
            return
        assert w13.dtype == w2.dtype == torch.bfloat16, (
            "MXFP4 must encode original BF16 experts, not MXFP8 dequantization"
        )
        self._zero_padding(layer, w13, w2)
        w13_weight, w13_scale = _quantize_mxfp4_moe_weight(w13)
        w2_weight, w2_scale = _quantize_mxfp4_moe_weight(w2)
        self._setup_kernel(layer, w13_weight, w2_weight, w13_scale, w2_scale)
        self.release_requantization_source_weights(layer)
        cast("Any", layer)._already_called_process_weights_after_loading = True


class MistralHopperOnlineMxfp4MoEMethod(Mxfp4OnlineMoEMethod):
    """Online BF16 -> MXFP4 routed experts on SM90 via Humming with CPU staging."""

    def __init__(self, *, moe: FusedMoEConfig) -> None:
        super().__init__(moe=moe, activation_quant_key=None)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        super().create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )
        if self.requantization_source is None:
            get_layerwise_info(layer).stage_on_cpu = True

    def _setup_kernel(
        self,
        layer: RoutedExperts,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
    ) -> None:
        if self.mxfp4_backend == Mxfp4MoeBackend.HUMMING:
            stage_moe_weights_for_humming(layer, w13, w2, w13_scale, w2_scale)
            get_layerwise_info(layer).stage_on_cpu = False
        super()._setup_kernel(layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)


ML5_MXFP4_MOE_METHODS = (
    MistralMxfp4Mxfp8BF16MoEMethod,
    MistralHopperOnlineMxfp4MoEMethod,
    Mxfp4MoEMethod,
)


class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(ModelOptMxFp8Config):
    """Opt-in MXFP4 routed experts; other modules retain ModelOpt MXFP8."""

    packed_routed_experts = False

    @classmethod
    def get_name(cls) -> str:  # type: ignore[override]
        return ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @classmethod
    def from_config(  # type: ignore[override]
        cls, config: dict[str, Any]
    ) -> "MistralModelOptMxfp4Mxfp8RoutedExpertsConfig":
        quant_config = cast(
            "MistralModelOptMxfp4Mxfp8RoutedExpertsConfig", super().from_config(config)
        )
        quantization = config.get("quantization") or {}
        quant_config.packed_routed_experts = bool(
            quantization.get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        )
        return quant_config

    @classmethod
    def override_quantization_method(  # type: ignore[override]
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MXFP8":
            return None
        if (
            hf_quant_cfg.get("quant_method")
            == ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION
        ):
            return None
        if user_quant == cls.get_name():
            return cls.get_name()
        quantization = hf_quant_cfg.get("quantization") or {}
        if user_quant is None and bool(
            quantization.get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        ):
            return cls.get_name()
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            if current_platform.is_device_capability(90):
                if self.packed_routed_experts:
                    return Mxfp4MoEMethod(moe=layer.moe_config)
                return MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)
            return MistralMxfp4Mxfp8BF16MoEMethod(
                moe=layer.moe_config, packed=self.packed_routed_experts
            )
        return super().get_quant_method(layer, prefix)


class MistralBf16Mxfp4Mxfp8RoutedExpertsConfig(
    MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
):
    """MXFP4 x MXFP8 routed experts with every other linear served in BF16.

    Accepts either a ModelOpt MXFP8 params.json block (`from_config`) or a BF16
    trainer checkpoint (`quantization: null`, built via default `__init__`).
    """

    def __init__(
        self,
        is_checkpoint_mxfp8_serialized: bool = True,
        kv_cache_quant_algo: str | None = None,
        exclude_modules: list[str] | None = None,
        moe_quant_algo: str | None = None,
    ) -> None:
        super().__init__(
            is_checkpoint_mxfp8_serialized,
            kv_cache_quant_algo,
            exclude_modules or [],
            moe_quant_algo,
        )

    @classmethod
    def get_name(cls) -> str:  # type: ignore[override]
        return ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def override_quantization_method(  # type: ignore[override]
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MXFP8":
            return None
        if user_quant == cls.get_name():
            return cls.get_name()
        if user_quant is None and hf_quant_cfg.get("quant_method") == cls.get_name():
            return cls.get_name()
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase | ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)
