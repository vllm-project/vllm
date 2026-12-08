# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatch
from typing import Any, cast

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
    init_fp8_linear_kernel,
    init_mxfp8_linear_kernel,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8 import (
    CutlassFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.cutlass import (
    CutlassFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.layers.attention import Attention, MLAAttention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    FusedMoeWeightScaleSupported,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    convert_to_fp8_moe_kernel_format,
    make_fp8_moe_kernel,
    make_fp8_moe_quant_config,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    WNA16WeightFormat,
    convert_to_wna16_moe_kernel_format,
    make_wna16_moe_kernel,
    make_wna16_moe_quant_config,
    select_wna16_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp8 import (
    select_mxfp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    convert_to_nvfp4_moe_kernel_format,
    is_global_sf_supported_for_nvfp4_backend,
    make_nvfp4_moe_kernel,
    make_nvfp4_moe_quant_config,
    nvfp4_backend_supports_csf_scales,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    expose_input_quant_key,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.modelopt_prq import (
    PRQ_QUANT_ALGOS,
    prq_quant_algo,
    prq_recipe,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    trtllm_nvfp4_hidden_alignment,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    FP8_SCALE_SENTINEL,
    process_fp8_input_tensor_strategy_moe,
    process_fp8_weight_channel_strategy,
    process_fp8_weight_tensor_strategy_moe,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_empty,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_nvfp4_linear_weight,
    dequantize_nvfp4_moe_weights,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    CSF_SCALE_ENCODINGS,
    csf_weights_transform,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    FP4_DTYPE,
    QuantKey,
    is_layer_skipped,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt8Static,
    kInt8StaticGroupScale,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    normalize_e4m3fn_to_e4m3fnuz,
    requantize_with_max_scale,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    refill_derived,
    replace_parameter,
    retire_parameter,
    set_weight_attrs,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.b12x import B12X_BLOCK_CODECS
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

# ``FP8_PB_WO`` is ModelOpt's canonical 2D block-FP8 name. Early composed
# Qwen3.8-Flash-Next checkpoints used ``FP8_BLOCK_SCALES`` for the same tensor
# layout, so retain it as a checkpoint-compatibility alias.
_BLOCK_FP8_MOE_ALGOS = ("FP8_PB_WO", "FP8_BLOCK_SCALES")

# Single source of truth for the ModelOpt linear algos.
#
# Each entry is (owning config's name, mixed-precision sub-config attribute).
# ``resolve`` turns the algo into a QuantSpec; this table only records which
# config object holds the checkpoint parameters resolve may read -- today just
# group_size, for the NVFP4 family and INT8_PB_WO.
#
# To add a format: one row here plus one row in resolve(). Every consumer below
# is derived, so nothing else needs editing.
LINEAR_ALGOS: dict[str, tuple[str, str]] = {
    # FP8 per-tensor weight + optional static activation scale.
    "FP8": ("modelopt", "fp8_config"),
    # FP8 per-channel weight scale + per-token activation scale.
    "FP8_PER_CHANNEL_PER_TOKEN": ("modelopt", "fp8_config"),
    # FP8 128x128 per-block weight (ModelOpt may emit this lowercase).
    "FP8_PB_WO": ("modelopt", "fp8_config"),
    # NVFP4 W4A4: 4-bit float weights AND 4-bit float activations.
    "NVFP4": ("modelopt_fp4", "nvfp4_config"),
    # W4A16 NVFP4: 4-bit float weights, fp16/bf16 activations.
    "W4A16_NVFP4": ("modelopt_fp4", "w4a16_nvfp4_config"),
    # MXFP8: e4m3 weights with per-32-block e8m0 scales.
    "MXFP8": ("modelopt_mxfp8", "mxfp8_config"),
    # INT8_PB_WO: int8 weights with per-block (group_size) scales, 16-bit
    # activations.
    "INT8_PB_WO": ("modelopt_int8", "int8_pb_wo_config"),
}

# MIXED_PRECISION is not a linear algo; it selects a per-layer algo from the
# table above. A top-level PRQ algo is a uniform recipe that the mixed config
# applies to every linear and routed-experts layer it does not exclude.
QUANT_ALGOS = [*LINEAR_ALGOS, "MIXED_PRECISION", *PRQ_QUANT_ALGOS]


def algos_owned_by(config_name: str) -> tuple[str, ...]:
    """The linear algos a given config accepts, for its quant_algo validation."""
    return tuple(a for a, (owner, _) in LINEAR_ALGOS.items() if owner == config_name)


def _pack_int8_pb_wo(weight: torch.Tensor) -> torch.Tensor:
    """An INT8_PB_WO int8 `[out, in]` weight in the WNA16 kernels' layout:
    uint8b128 (`q + 128`), four per int32 along the input dim."""
    if weight.dtype != torch.int8:
        raise ValueError(f"expected an int8 weight, got {weight.dtype}")
    return (weight.contiguous().view(torch.uint8) ^ 0x80).view(torch.int32)


class ModelOptKVCacheMethod(BaseKVCacheMethod):
    """Supports loading kv-cache scaling factors from FP8 or NVFP4 checkpoints."""

    def __init__(self, quant_config: "ModelOptQuantConfigBase"):
        super().__init__(quant_config)


class ModelOptQuantConfigBase(QuantizationConfig):
    # ModelOpt quant-algo string, set by each subclass. Fed to resolve() to
    # build the QuantSpec for the generic ModelOptLinearMethod. The mixed
    # config resolves the algo per-prefix instead and does not set this.
    quant_method: str

    FusedMoEMethodCls: type = FusedMoEMethodBase
    KVCacheMethodCls: type = BaseKVCacheMethod

    def __init__(
        self,
        exclude_modules: list[str],
    ):
        super().__init__()
        self.exclude_modules: list[str] = exclude_modules

    def is_layer_excluded(self, prefix: str) -> bool:
        """Check if a layer should be excluded from quantization.

        Handles both exact matching (for fused layers) and ModelOpt wildcard matching.

        The ModelOpt exclude_modules list is a list of wildcards.
        """
        if len(self.exclude_modules) == 0:
            return False

        # A fused layer is excluded when all its shards are, by any rule: vLLM
        # fuses Mamba2 in_proj slices that a checkpoint may exclude in different
        # ways. When its shards are unquantized but not all excluded
        # (MIXED_PRECISION shards missing from quantized_layers), only its own
        # name can exclude it. Shards are never fused layers themselves (identity
        # entries such as "w1": ["w1"] are skipped), so this recurses once.
        base, _, proj_name = prefix.rpartition(".")
        shards = [
            f"{base}.{shard}"
            for shard in self.packed_modules_mapping.get(proj_name, ())
            if shard != proj_name
        ]
        if shards:
            if all(self.is_layer_excluded(shard) for shard in shards):
                return True
            if all(self.get_linear_format(shard) is None for shard in shards):
                return self._matches_exclude_modules(prefix)

        # Exact names must cover all shards of a fused layer or none.
        if is_layer_skipped(prefix, self.exclude_modules, self.packed_modules_mapping):
            return True
        return self._matches_exclude_modules(prefix)

    def _matches_exclude_modules(self, prefix: str) -> bool:
        # TODO: Substring matching is only needed for checkpoints generated by
        # ModelOpt < 0.39.0; newer ones list wildcards.
        return any(
            pattern in prefix or fnmatch(prefix, pattern)
            for pattern in self.exclude_modules
        )

    def get_linear_format(self, prefix: str) -> Hashable:
        return None if self.is_layer_excluded(prefix) else self.quant_method

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        # handle kv-cache first so we can focus only on weight quantization thereafter
        if isinstance(layer, (Attention, MLAAttention)):
            return self.KVCacheMethodCls(self)

        # handle exclusion
        if self.is_layer_excluded(prefix):
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                return UnquantizedLinearMethod()
            return None

        # TODO: This special hard coded logic is not needed for quantized checkpoints
        # generated by ModelOpt >= 0.39.0 where they are handled naturally by the
        # exclude_modules config. But need to keep them for loading quantized
        # checkpoints generated by older versions. Then check substring matching
        # for patterns not caught by exact match
        if (
            "vision_tower" in prefix
            or "vision_model" in prefix
            or "vit_large_projector" in prefix
        ):
            return UnquantizedLinearMethod()

        # now, the layer is quantized, handle it here
        if isinstance(layer, (LinearBase, ParallelLMHead)):
            return build_linear_method(self, self.quant_method, prefix)
        elif isinstance(layer, RoutedExperts):
            return self.FusedMoEMethodCls(
                quant_config=self, moe_config=layer.moe_config
            )

        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper):
        if len(self.exclude_modules) > 0:
            # This is a workaround for the weights remapping issue:
            # https://github.com/vllm-project/vllm/issues/28072
            # Right now, the Nvidia ModelOpt library use just one wildcard pattern:
            #        module_path*
            # It gets applied if the whole tree of modules rooted at module_path
            # is not quantized. Here we replace such pattern by 2 patterns that are
            # collectively equivalent to the original pattern:
            #        module_path
            #        module_path.*
            new_exclude_modules = []
            for exclude in self.exclude_modules:
                if len(exclude) >= 2 and exclude[-1] == "*" and exclude[-2] != ".":
                    new_exclude_modules.append(exclude[:-1])
                    new_exclude_modules.append(exclude[:-1] + ".*")
                else:
                    new_exclude_modules.append(exclude)

            self.exclude_modules = hf_to_vllm_mapper.apply_list(new_exclude_modules)

    @staticmethod
    def _extract_modelopt_quant_algo(
        hf_quant_cfg: dict[str, Any] | None,
    ) -> str | None:
        """Extract upper-cased quant_algo from a modelopt config.

        Returns the quant_algo string (upper-cased), or None if the config
        is not a modelopt config.
        """
        if hf_quant_cfg is None:
            return None
        if not hf_quant_cfg.get("quant_method", "").lower().startswith("modelopt"):
            return None
        if "quantization" in hf_quant_cfg:
            quant_config = hf_quant_cfg["quantization"]
            if isinstance(quant_config, dict):
                return prq_quant_algo(str(quant_config.get("quant_algo", "")).upper())
            return None
        # Old NRV names of PRQ formats resolve to their PRQ names.
        return prq_quant_algo(str(hf_quant_cfg.get("quant_algo", "")).upper())

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["hf_quant_config.json"]

    @classmethod
    def _from_config(
        cls,
        *,
        quant_method: str,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        original_config: dict[str, Any],
        group_size: int | None,
    ) -> "ModelOptQuantConfigBase":
        raise NotImplementedError("Please implement this function in sub classes")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ModelOptQuantConfigBase":
        # Handle both ModelOpt format and compressed-tensors style format
        if "quantization" in config:
            # Traditional ModelOpt format:
            # {"quantization": {"quant_algo": "..."}}
            quant_config = cls.get_from_keys(config, ["quantization"])
            if not isinstance(quant_config, dict):
                raise ValueError("Expected 'quantization' to be a dictionary in config")

            quant_method = quant_config.get("quant_algo")

            # Handle kv_cache_quant_algo with proper type validation
            kv_cache_quant_method = quant_config.get("kv_cache_quant_algo")

            # Handle group_size with proper type validation
            group_size_raw = quant_config.get("group_size")

            # "exclude_modules" is the key in the legacy hf_quant_config.json
            exclude_modules = quant_config.get("exclude_modules", [])
        else:
            # Compressed-tensors style format (config.json quantization_config):
            # {"quant_algo": "...", "quant_method": "modelopt"}
            quant_method = config.get("quant_algo")

            # "kv_cache_scheme" (a dict) instead of "kv_cache_quant_algo" (a string).
            kv_cache_scheme = config.get("kv_cache_scheme")
            if isinstance(kv_cache_scheme, dict) and (
                kv_cache_scheme.get("type") == "float"
                and kv_cache_scheme.get("num_bits") == 8
            ):
                kv_cache_quant_method = "FP8"
            else:
                kv_cache_quant_method = None

            # ModelOpt checkpoints use either key across export versions.
            exclude_modules = config.get("ignore", config.get("exclude_modules", []))
            group_size_raw = config.get("group_size")

        if not quant_method:
            raise ValueError("Missing 'quant_algo' in quantization config")

        # Normalize quant_algo for robust matching (ModelOpt may emit lowercase;
        # old NRV names of PRQ formats resolve to their PRQ names).
        quant_method = prq_quant_algo(str(quant_method).upper())

        if kv_cache_quant_method is None:
            # No KV cache quantization, keep this branch just to have this comment
            pass
        elif not isinstance(kv_cache_quant_method, str):
            raise ValueError(
                f"kv_cache_quant_algo must be a string, got "
                f"{type(kv_cache_quant_method)}"
            )
        else:
            kv_cache_quant_method = kv_cache_quant_method.upper()

        if not isinstance(exclude_modules, list):
            raise ValueError(
                f"exclude_modules must be a list, got {type(exclude_modules)}"
            )

        if group_size_raw is None:
            group_size = None
        elif isinstance(group_size_raw, int):
            group_size = group_size_raw
        else:
            try:
                group_size = int(group_size_raw)
            except (ValueError, TypeError):
                raise ValueError(
                    f"group_size must be an integer, got {type(group_size_raw)}"
                ) from None

        if quant_method not in QUANT_ALGOS:
            raise ValueError(
                f"ModelOpt currently only supports: {QUANT_ALGOS} "
                "quantizations in vLLM. Please check the "
                "`hf_quant_config.json` file for your model's "
                "quant configuration."
            )
        return cls._from_config(
            quant_method=quant_method,
            kv_cache_quant_method=kv_cache_quant_method,
            exclude_modules=exclude_modules,
            group_size=group_size,
            original_config=config,
        )


class ModelOptFp8Config(ModelOptQuantConfigBase):
    """Config class for ModelOpt FP8."""

    def __init__(
        self,
        quant_method: str,
        is_checkpoint_fp8_serialized: bool,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
    ) -> None:
        super().__init__(exclude_modules)
        self.quant_method = quant_method
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.kv_cache_quant_method = kv_cache_quant_method

        # Validate the quant_algo; resolve() maps it to a QuantSpec at dispatch.
        supported = algos_owned_by("modelopt")
        if self.quant_method not in supported:
            raise ValueError(
                "Unsupported ModelOpt FP8 quant_algo for vLLM: "
                f"{self.quant_method}. Supported: {' / '.join(supported)}."
            )

    def has_blocked_weights(self) -> bool:
        # Gates "+quant_fp8" in VllmConfig. FP8_PB_WO runs the block-scaled
        # kernels, whose DeepGEMM path needs UE8M0-packed group scales; without
        # the op enabled QuantFP8 falls back to forward_native, which emits
        # unpacked fp32 scales and the GEMM fails to launch.
        return self.quant_method == "FP8_PB_WO"

    def get_name(self) -> QuantizationMethods:
        return "modelopt"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        algo = cls._extract_modelopt_quant_algo(hf_quant_cfg)
        if algo is not None and algo == "FP8":
            return "modelopt"
        return None

    @classmethod
    def _from_config(
        cls,
        *,
        quant_method: str,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        original_config: dict[str, Any],
        **kwargs: Any,
    ) -> "ModelOptFp8Config":
        is_checkpoint_fp8_serialized = "FP8" in quant_method

        return cls(
            quant_method,
            is_checkpoint_fp8_serialized,
            kv_cache_quant_method,
            exclude_modules,
        )


class ModelOptFp8MoEMethod(FusedMoEMethodBase):
    """MoE method for ModelOpt FP8.
    Supports loading FP8 checkpoints with static weight scale and
    activation scale.

    Args:
        quant_config: The ModelOpt quantization config.

    """

    def __init__(
        self,
        quant_config: ModelOptFp8Config,
        moe_config: FusedMoEConfig,
    ) -> None:
        super().__init__(moe_config)
        self.quant_config = quant_config
        assert self.quant_config.is_checkpoint_fp8_serialized

        # Select Fp8 MoE backend
        self.fp8_backend, self.experts_cls = select_fp8_moe_backend(
            config=self.moe,
            weight_key=kFp8StaticTensorSym,
            activation_key=kFp8StaticTensorSym,
        )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.orig_dtype = params_dtype
        layer.num_experts = num_experts

        # Use FP8 dtype if checkpoint is serialized
        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_fp8_serialized
            else params_dtype
        )
        weight_loader = extra_weight_attrs.get("weight_loader")

        w13_num_shards = 2 if self.moe.is_act_and_mul else 1

        w13_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size,
                dtype=weight_dtype,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight", w13_weight)

        w2_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=weight_dtype,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight", w2_weight)

        # WEIGHT SCALES - Per-tensor scaling for ModelOpts
        # For gated MoE, allocate 2 scales for w1 and w3 respectively.
        # They will be combined to a single scale after weight loading.
        # For non-gated MoE, allocate 1 scale for w13.
        w13_weight_scale = PerTensorScaleParameter(
            data=torch.full(
                (num_experts, w13_num_shards),
                1.0,
                dtype=torch.float32,
            ),
            weight_loader=weight_loader,
        )
        w2_weight_scale = PerTensorScaleParameter(
            data=torch.full((num_experts,), 1.0, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        # INPUT SCALES - Per-tensor scaling for ModelOpt
        w13_input_scale = PerTensorScaleParameter(
            data=torch.full((num_experts,), 1.0, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        w2_input_scale = PerTensorScaleParameter(
            data=torch.full((num_experts,), 1.0, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_input_scale", w13_input_scale)
        layer.register_parameter("w2_input_scale", w2_input_scale)

    def _setup_kernel(
        self,
        layer: RoutedExperts,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor,
        w2_input_scale: torch.Tensor,
    ):
        w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
            experts_cls=self.experts_cls,
            layer=layer,
            w13=w13,
            w2=w2,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            w13_input_scale=w13_input_scale,
            w2_input_scale=w2_input_scale,
        )

        # Replace parameters with updated versions. Note that this helper
        # function ensures the replacement is compatible with RL weight reloads.
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight_scale", w2_scale)

        # Setup modular kernel.
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.experts_cls is not None
        self.moe_kernel = make_fp8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            fp8_backend=self.fp8_backend,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)
        self.moe_kernel.fused_experts.keep_constants(layer)

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_scale = layer.w13_weight_scale
        w2_scale = layer.w2_weight_scale
        w13_input_scale = layer.w13_input_scale
        w2_input_scale = layer.w2_input_scale

        # Per tensor kernels require single activation scale. Use the max.
        w13_input_scale, w2_input_scale = process_fp8_input_tensor_strategy_moe(
            w13_input_scale,
            w2_input_scale,
            layer.moe_config.moe_parallel_config.enable_eplb,
        )
        replace_parameter(layer, "w13_input_scale", w13_input_scale)
        replace_parameter(layer, "w2_input_scale", w2_input_scale)

        # Per tensor kernels require single weight scale for w13 per expert, but
        # on disk there is a scale for w1 and w3. Use the max to requantize.
        shard_size = layer.intermediate_size_per_partition
        w13, w13_scale = process_fp8_weight_tensor_strategy_moe(
            w13,
            w13_scale,
            shard_size,
            num_experts=layer.w13_weight.shape[0],
            is_act_and_mul=self.moe.is_act_and_mul,
        )

        # Shuffle weights to runtime format and setup kernel.
        self._setup_kernel(
            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
        )

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        w1_scale = layer.w13_weight_scale
        w2_scale = layer.w2_weight_scale
        a1_scale = layer.w13_input_scale
        a2_scale = layer.w2_input_scale

        return make_fp8_moe_quant_config(
            fp8_backend=self.fp8_backend,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            layer=layer,
        )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply_monolithic(
            x,
            layer.w13_weight,
            layer.w2_weight,
            router_logits,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            num_expert_group=layer.num_expert_group,
            topk_group=layer.topk_group,
            e_score_correction_bias=layer.e_score_correction_bias,
            routed_scaling_factor=layer.routed_scaling_factor,
            routing_sink=layer.routing_sink,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert not self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


ModelOptFp8Config.FusedMoEMethodCls = ModelOptFp8MoEMethod
ModelOptFp8Config.KVCacheMethodCls = ModelOptKVCacheMethod


class ModelOptNvFp4Config(ModelOptQuantConfigBase):
    """Config class for ModelOpt FP4."""

    def __init__(
        self,
        quant_method: str = "NVFP4",
        is_checkpoint_nvfp4_serialized: bool = False,
        kv_cache_quant_algo: str | None = None,
        exclude_modules: list[str] | None = None,
        group_size: int = 16,
        *,
        quantization_args: QuantizationConfigArgs | None = None,
        weight_scale_encoding: str | None = None,
    ) -> None:
        if exclude_modules is None:
            exclude_modules = []
        super().__init__(exclude_modules)
        self.quant_method = quant_method
        self.is_checkpoint_nvfp4_serialized = is_checkpoint_nvfp4_serialized
        moe_spec = quantization_args.moe if quantization_args is not None else None
        self.moe_activation_override: QuantKey | None = (
            moe_spec.activation if moe_spec is not None else None
        )
        if weight_scale_encoding is not None and (
            weight_scale_encoding not in CSF_SCALE_ENCODINGS
        ):
            raise ValueError(
                f"unsupported weight_scale_encoding: {weight_scale_encoding}"
            )
        # CSF weight_scale_encoding of the checkpoint's block scales, if any.
        self.weight_scale_encoding = weight_scale_encoding
        if is_checkpoint_nvfp4_serialized:
            self.group_size = group_size
            self.kv_cache_quant_algo = kv_cache_quant_algo

        # Validate the quant_algo; resolve() maps it to a QuantSpec at dispatch.
        # NVFP4       -> W4A4: cutlass NVFP4 GEMM with input quantization
        # W4A16_NVFP4 -> W4A16: FP4 Marlin GEMM with bf16/fp16 activations
        supported = algos_owned_by("modelopt_fp4")
        if quant_method not in supported:
            raise ValueError(
                f"Unsupported ModelOpt NVFP4 quant_algo: {quant_method}. "
                f"Supported: {' / '.join(supported)}."
            )

    def get_name(self) -> QuantizationMethods:
        return "modelopt_fp4"

    def get_checkpoint_weight_mapper(self) -> WeightsMapper:  # type: ignore[override]
        """Pair CSF scale streams, on top of the usual name mappings."""
        mapper = super().get_checkpoint_weight_mapper()
        encoding = self.weight_scale_encoding
        if encoding is None:
            return mapper
        transform = csf_weights_transform((encoding,))
        return mapper | WeightsMapper(weights_transforms=[transform])

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half, torch.float8_e4m3fn]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        algo = cls._extract_modelopt_quant_algo(hf_quant_cfg)
        if algo is not None and ("NVFP4" in algo or "FP4" in algo):
            return "modelopt_fp4"
        return None

    @classmethod
    def _from_config(
        cls,
        *,
        quant_method: str,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        original_config: dict[str, Any],
        group_size: int | None,
        **kwargs: Any,
    ) -> "ModelOptNvFp4Config":
        is_checkpoint_nvfp4_serialized = "NVFP4" in quant_method

        # A checkpoint can declare quant_algo "NVFP4" yet quantize weights
        # only (input_activations is null in every config group). The W4A4
        # MoE path then folds an uninitialized input_scale that was never
        # loaded and can zero every expert, so route it through W4A16.
        if quant_method == "NVFP4":
            config_groups = original_config.get("config_groups")
            if (
                isinstance(config_groups, dict)
                and config_groups
                and all(
                    isinstance(group, dict) and group.get("input_activations") is None
                    for group in config_groups.values()
                )
            ):
                quant_method = "W4A16_NVFP4"

        if group_size is None:
            group_size = 16  # Default value

        weight_scale_encoding = original_config.get("weight_scale_encoding")
        quantization = original_config.get("quantization")
        if weight_scale_encoding is None and isinstance(quantization, dict):
            weight_scale_encoding = quantization.get("weight_scale_encoding")

        # For FP4, these fields are required
        if is_checkpoint_nvfp4_serialized and "quantization" in original_config:
            # Check if required fields are present in the quantization config
            quant_config = original_config["quantization"]
            required_fields = ["group_size", "kv_cache_quant_algo", "exclude_modules"]
            missing_fields = [
                field for field in required_fields if field not in quant_config
            ]
            if missing_fields:
                raise ValueError(
                    f"NVFP4 quantization requires the following fields in "
                    f"hf_quant_config.json: {missing_fields}"
                )

        return cls(
            quant_method,
            is_checkpoint_nvfp4_serialized,
            kv_cache_quant_method,
            exclude_modules,
            group_size,
            quantization_args=original_config.get("_online_quantization_args"),
            weight_scale_encoding=weight_scale_encoding,
        )


_HYBRID_RELOAD_ERROR = (
    "Weight reloading is not supported for NVFP4 MoE layers that run decode "
    "rows on W4A16 (B12X on SM12x, CuTe DSL on SM100). Set "
    "VLLM_STRICT_QUANT_SCHEME=1 to keep the W4A4 kernel for these layers."
)


class ModelOptNvFp4FusedMoE(FusedMoEMethodBase):
    """MoE Method for FP4 Quantization.

    Args:
        quant_config: NVFP4 Quant Config

    """

    supports_pre_processed_weights = True
    accepts_quantized_input = True

    def __init__(
        self,
        quant_config: ModelOptNvFp4Config,
        moe_config: FusedMoEConfig,
        scale_encoding: str | None = None,
    ) -> None:
        super().__init__(moe_config)
        self.quant_config = quant_config
        self.use_a16 = quant_config.quant_method == "W4A16_NVFP4"
        if scale_encoding is None:
            scale_encoding = quant_config.weight_scale_encoding
        # Whether the selected backend reads the activation input scales.
        self.uses_input_scales = True
        activation_key = None if self.use_a16 else kNvfp4Dynamic

        if quant_config.moe_activation_override is not None:
            if self.use_a16:
                raise ValueError(
                    "NVFP4 activation overrides require a W4A4 checkpoint."
                )
            activation_key = quant_config.moe_activation_override
            if activation_key not in (kNvfp4Dynamic, kNvfp4DynamicToken):
                raise ValueError(
                    "Unsupported ModelOpt NVFP4 MoE activation override: "
                    f"{activation_key}. Use quantization_config.moe.activation="
                    "'nvfp4_per_token' or omit the override."
                )
        self.per_token_activation = activation_key == kNvfp4DynamicToken

        self.nvfp4_backend, self.experts_cls = select_nvfp4_moe_backend(
            config=self.moe,
            weight_key=kNvfp4Static,
            activation_key=activation_key,
        )
        self.use_global_sf = is_global_sf_supported_for_nvfp4_backend(
            self.nvfp4_backend
        )
        # Backends that read `csf` scales keep them compressed; the others get
        # the scales decoded at load.
        self.csf_scales = (scale_encoding or "").lower() == "csf" and (
            nvfp4_backend_supports_csf_scales(
                self.nvfp4_backend, self.moe, self.use_a16
            )
        )
        if self.csf_scales:
            logger.info_once("Keeping CSF-compressed NVFP4 MoE scales on the GPU.")
        # SM12x: W4A16 decode rows on B12X next to the CUTLASS W4A4 prefill rows
        # (fused_moe/nvfp4_hybrid.py); decided per layer in create_weights.
        self.nvfp4_hybrid_reason: str | None = "not created"
        self.nvfp4_hybrid = None
        self.nvfp4_hybrid_loaded = False
        # SM100 CuTe DSL backend: W4A16 decode rows on the W4A4 weights
        # (prq_cutedsl.NvFp4CuteDslA16); decided in create_weights.
        self.cutedsl_a16_reason: str | None = "not created"
        self.cutedsl_a16 = None

    def uses_weight_scale_2_pattern(self) -> bool:
        """FP4 variants use 'weight_scale_2' pattern for per-tensor weight scales."""
        return True

    def dequantize_weight(
        self, layer: torch.nn.Module
    ) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
        """Yield `(experts, w13, w2)` dequantized ModelOpt NVFP4 experts."""
        return dequantize_nvfp4_moe_weights(
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w13_weight_scale_2,
            layer.w2_weight,
            layer.w2_weight_scale,
            layer.w2_weight_scale_2,
            layer.params_dtype,
            group_size=self.quant_config.group_size,
            invert_global_scales=False,
        )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        assert self.quant_config.is_checkpoint_nvfp4_serialized

        layer.num_experts = num_experts
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config
        weight_dtype = torch.uint8
        weight_scale_dtype = torch.float8_e4m3fn
        weight_loader = extra_weight_attrs.get("weight_loader")
        global_num_experts = extra_weight_attrs.get("global_num_experts")
        w13_num_shards = 2 if self.moe.is_act_and_mul else 1
        # GEMM 1
        w13_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                # 2 fp4 items are packed in the input dimension
                hidden_size // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight", w13_weight)

        # GEMM 2
        w2_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                hidden_size,
                # 2 fp4 items are packed in the input dimension
                intermediate_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight", w2_weight)

        w13_weight_scale = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                # 2 fp4 items are packed in the input dimension
                hidden_size // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        w2_weight_scale = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                hidden_size,
                # 2 fp4 items are packed in the input dimension
                intermediate_size_per_partition // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
        )

        w13_weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(num_experts, w13_num_shards, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale_2", w13_weight_scale_2)

        w2_weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(num_experts, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale_2", w2_weight_scale_2)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.TENSOR.value}
        )

        global_sf_num_experts = (
            global_num_experts if self.use_global_sf else num_experts
        )
        w13_input_scale = PerTensorScaleParameter(
            data=torch.empty(
                global_sf_num_experts,
                w13_num_shards,
                dtype=torch.float32,
            ),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_input_scale", w13_input_scale)

        w2_input_scale = PerTensorScaleParameter(
            data=torch.empty(global_sf_num_experts, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_input_scale", w2_input_scale)

        # Keep dummy scales positive and gate/up global scales identical.
        for param, value in (
            (w13_weight_scale, 1.0),
            (w2_weight_scale, 1.0),
            (w13_weight_scale_2, 1e-3),
            (w2_weight_scale_2, 1e-3),
            (w13_input_scale, 1e-2),
            (w2_input_scale, 1e-2),
        ):
            set_weight_attrs(param, {"dummy_weight_value": value})
        self._select_nvfp4_hybrid(layer)

    def _select_nvfp4_hybrid(self, layer: RoutedExperts) -> None:
        """W4A16 decode rows on the W4A4 weights, one rule per backend (each
        reason function rejects the other backend): FlashInfer CUTLASS on SM12x
        runs them on B12X (nvfp4_hybrid; the layer enters through the PRQ
        splitting op), FlashInfer CuTe DSL on SM100/SM103 on the CuTe DSL W4A16
        runner (prq_cutedsl; inside the piecewise graphs, split by the GPU
        decode count). VLLM_STRICT_QUANT_SCHEME=1 keeps W4A4 for both."""
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.layers.fused_moe import nvfp4_hybrid, prq_cutedsl

        config = get_current_vllm_config_or_none()
        hybrid = nvfp4_hybrid.unsupported_reason(self, config)
        cutedsl = prq_cutedsl.nvfp4_a16_reason(self, config)
        if layer.apply_router_weight_on_input:
            # The W4A16 calls weight the expert outputs, not the inputs.
            hybrid = hybrid or "router weight on input"
            cutedsl = cutedsl or "router weight on input"
        self.nvfp4_hybrid_reason, self.cutedsl_a16_reason = hybrid, cutedsl
        if self.nvfp4_backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL:
            reason = cutedsl
        elif self.nvfp4_backend == NvFp4MoeBackend.FLASHINFER_CUTLASS and (
            current_platform.is_device_capability_family(120)
        ):
            reason = hybrid
        else:
            reason = None  # no W4A16 decode path for this backend
        if reason is not None:
            logger.warning_once("NVFP4 MoE decode rows run W4A4 (%s)", reason)
        if hybrid is None and config is not None:
            from vllm.model_executor.kernels.linear.nvfp4.hybrid import (
                _add_splitting_op,
            )

            _add_splitting_op(config, nvfp4_hybrid.SPLITTING_OP)
        if cutedsl is None:
            from vllm.model_executor.layers.quantization.modelopt_prq import (
                _graph_sizes,
            )

            # FULL graph sizes to warm (and the engine checks of PRQ graphs).
            self.cutedsl_a16_sizes = _graph_sizes(config, splitting_ops=False)

    def moe_forward_entry(self, has_shared_experts: bool):
        """SM12x hybrid layers enter through vllm::prq_moe_forward_out (a
        piecewise splitting op); None keeps the default MoE forward op (also
        for the SM100 CuTe DSL A16 layers, which run inside the graphs)."""
        if self.nvfp4_hybrid_reason is None and has_shared_experts:
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            breakable = config is not None and getattr(
                config.compilation_config, "use_breakable_cudagraph", False
            )
            if breakable and not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
                # This layer's shared experts can run on their own stream; an
                # eager break would end a capture segment while it runs.
                self.nvfp4_hybrid_reason = (
                    "breakable CUDA graphs with the shared-experts stream"
                )
                logger.warning_once(
                    "NVFP4 MoE decode rows run W4A4 on SM12x (%s)",
                    self.nvfp4_hybrid_reason,
                )
        if self.nvfp4_hybrid_reason is not None:
            return None
        from vllm.model_executor.layers.quantization.modelopt_prq import (
            _prq_moe_entry,
            _prq_moe_shared_entry,
        )

        return _prq_moe_shared_entry if has_shared_experts else _prq_moe_entry

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        """Convert NVFP4 MoE weights into kernel format and setup the kernel."""
        if (
            self.nvfp4_hybrid is not None
            or getattr(self, "cutedsl_a16", None) is not None
        ):
            raise RuntimeError(_HYBRID_RELOAD_ERROR)
        if is_weights_pre_processed():
            if self.nvfp4_backend not in (
                NvFp4MoeBackend.FLASHINFER_TRTLLM,
                NvFp4MoeBackend.VLLM_CUTLASS,
            ):
                raise RuntimeError(
                    "pre-processed weights require FLASHINFER_TRTLLM or "
                    f"VLLM_CUTLASS MoE backend, got {self.nvfp4_backend}"
                )
            self._restore_padded_moe_dims(layer)
            self._build_moe_kernel(layer)
            return

        if self.per_token_activation:
            layer.w13_input_scale.data.fill_(1.0)
            layer.w2_input_scale.data.fill_(1.0)

        # Use a single gscale for w13.
        if self.moe.is_act_and_mul and not torch.allclose(
            layer.w13_weight_scale_2[:, 0], layer.w13_weight_scale_2[:, 1]
        ):
            logger.warning_once(
                "w1_weight_scale_2 must match w3_weight_scale_2. "
                "Accuracy may be affected."
            )
        w13_weight_scale_2 = layer.w13_weight_scale_2[:, 0].contiguous()

        (
            w13,
            w13_scale,
            w13_scale_2,
            a13_scale,
            w2,
            w2_scale,
            w2_scale_2,
            a2_scale,
        ) = convert_to_nvfp4_moe_kernel_format(
            nvfp4_backend=self.nvfp4_backend,
            layer=layer,
            w13=layer.w13_weight,
            w13_scale=layer.w13_weight_scale,
            w13_scale_2=w13_weight_scale_2,
            a13_scale=layer.w13_input_scale,
            w2=layer.w2_weight,
            w2_scale=layer.w2_weight_scale,
            w2_scale_2=layer.w2_weight_scale_2,
            a2_scale=layer.w2_input_scale,
            is_act_and_mul=self.moe.is_act_and_mul,
            use_a16=self.use_a16,
            trtllm_hidden_alignment=trtllm_nvfp4_hidden_alignment(
                per_token_activation=self.per_token_activation,
                is_act_and_mul=self.moe.is_act_and_mul,
            ),
            csf_scales=self.csf_scales,
        )

        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w13_weight_scale_2", w13_scale_2)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w2_weight_scale", w2_scale)
        replace_parameter(layer, "w2_weight_scale_2", w2_scale_2)
        # Weight-only backends (Marlin, Humming) return no input scales: the
        # loaded ones keep their data, retired, and the kernel config gets None.
        self.uses_input_scales = a13_scale is not None
        if self.uses_input_scales:
            replace_parameter(layer, "w13_input_scale", a13_scale)
            replace_parameter(layer, "w2_input_scale", a2_scale)
        else:
            retire_parameter(layer, "w13_input_scale")
            retire_parameter(layer, "w2_input_scale")

        # FlashInferExperts folds the input scale into weight_scale_2 in place;
        # B12X W4A16 needs the weight-only global scales from before the fold.
        hybrid = self.nvfp4_hybrid_reason is None
        if hybrid:
            w13_global_scale = layer.w13_weight_scale_2.detach().clone()
            w2_global_scale = layer.w2_weight_scale_2.detach().clone()
        self._build_moe_kernel(layer)
        if hybrid:
            self._build_nvfp4_hybrid(layer, w13_global_scale, w2_global_scale)
        if self.cutedsl_a16_reason is None:
            self._build_cutedsl_a16(layer)

    def _build_nvfp4_hybrid(
        self,
        layer: RoutedExperts,
        w13_global_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
    ) -> None:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.layers.fused_moe.nvfp4_hybrid import NvFp4HybridMoE

        assert self.moe_kernel is not None
        if self.moe_kernel.can_overlap_shared_experts:
            raise RuntimeError(
                "NVFP4 MoE hybrid needs a synchronous prepare/finalize: the "
                "decode rows do not run the shared experts inside the kernel"
            )
        config = get_current_vllm_config_or_none()
        prefix = getattr(layer, "layer_name", "")
        if self.nvfp4_hybrid_loaded:
            # A reload of a layer that kept W4A4 at load: it stays on W4A4
            # (hybrid layers reject reloads, see process_weights_after_loading).
            return
        self.nvfp4_hybrid_loaded = True
        # Random dummy weights have no meaningful scales to check. An
        # inconclusive check (W4A4 clipping) keeps this layer on W4A4; this
        # happens before the warmup and before any graph capture, so nothing
        # recorded holds the hybrid. So does an expert shape without a B12X
        # W4A16 tile (planning raises ValueError "no valid W4A16 tile config").
        dummy = config is not None and config.load_config.load_format == "dummy"
        try:
            hybrid = NvFp4HybridMoE(
                layer, self, w13_global_scale, w2_global_scale, config
            )
            if not dummy and hybrid.check_scales(prefix) is None:
                return
            hybrid.warmup()
        except ValueError as error:
            if "no valid W4A16 tile config" not in str(error):
                raise
            logger.warning(
                "NVFP4 MoE decode rows run W4A4 for %s: B12X has no W4A16 tile "
                "for this expert shape (%s)",
                prefix,
                error,
            )
            return
        # Only an accepted layer asks Model Runner V2 for the GPU decode count
        # (a layer that keeps W4A4 needs no count kernel or extra profile).
        from vllm.model_executor.layers.quantization.utils.phase_split import (
            enable_device_split,
        )

        enable_device_split(layer)
        self.nvfp4_hybrid = hybrid
        logger.info_once(
            "NVFP4 MoE hybrid: prefill rows on FlashInfer CUTLASS W4A4, decode "
            "rows on B12X W4A16"
        )
        logger.debug(
            "NVFP4 MoE hybrid %s: shared B12X scratch %d bytes for this layer; "
            "separate eager and per-graph-size buffers would hold %d bytes",
            prefix,
            hybrid.scratch_bytes,
            hybrid.separate_scratch_bytes,
        )

    def check_weight_reload(self) -> None:
        """Called by the reload entry before any parameter is written. The
        W4A16 decode objects keep derived scales that a reload (in particular
        a kernel-format one, which skips process_weights_after_loading) would
        leave stale."""
        if (
            self.nvfp4_hybrid is not None
            or getattr(self, "cutedsl_a16", None) is not None
        ):
            raise RuntimeError(_HYBRID_RELOAD_ERROR)

    def _build_cutedsl_a16(self, layer) -> None:
        from vllm.model_executor.layers.fused_moe.prq_cutedsl import NvFp4CuteDslA16
        from vllm.model_executor.layers.quantization.utils.phase_split import (
            enable_device_split,
        )

        assert self.moe_kernel is not None
        if self.moe_kernel.can_overlap_shared_experts or getattr(
            layer, "localized_shards", None
        ):
            # The A16 call runs no shared experts and no localized shards.
            logger.warning_once(
                "NVFP4 CuTe DSL MoE decode rows run W4A4 (shared-expert overlap "
                "or localized shards)"
            )
            return
        a16 = NvFp4CuteDslA16(layer, self, get_current_vllm_config_or_none())
        a16.warmup(self.cutedsl_a16_sizes)
        # The split runs inside the piecewise graphs (every-step GPU count).
        enable_device_split(layer, every_step=True)
        self.cutedsl_a16 = a16
        logger.info_once("NVFP4 CuTe DSL MoE: prefill rows W4A4, decode rows W4A16")

    def _build_moe_kernel(self, layer: RoutedExperts) -> None:
        """Build the modular MoE kernel from the (already in-format) weights."""
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.experts_cls is not None
        self.moe_kernel = make_nvfp4_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            backend=self.nvfp4_backend,
            routing_tables=layer._expert_routing_tables(),
            per_token_activation=self.per_token_activation,
            csf_scales=self.csf_scales,
        )
        self.moe_kernel.fused_experts.keep_constants(layer)
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def _restore_padded_moe_dims(self, layer: RoutedExperts) -> None:
        """Recover the padded `moe_config` dims from the exported weights."""
        mc = layer.moe_config
        padded_hidden = layer.w2_weight.shape[1]
        if padded_hidden != mc.hidden_dim:
            if mc.hidden_dim_unpadded is None:
                mc.hidden_dim_unpadded = mc.hidden_dim
            mc.hidden_dim = padded_hidden
        mc.intermediate_size_per_partition = layer.w2_weight.shape[2] * 2

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        return make_nvfp4_moe_quant_config(
            backend=self.nvfp4_backend,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w13_scale_2=layer.w13_weight_scale_2,
            w2_scale_2=layer.w2_weight_scale_2,
            a13_scale=layer.w13_input_scale if self.uses_input_scales else None,
            a2_scale=layer.w2_input_scale if self.uses_input_scales else None,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            swiglu_alpha=getattr(layer, "swiglu_alpha", None),
            swiglu_beta=getattr(layer, "swiglu_beta", None),
            layer=layer,
            use_a16=self.use_a16,
        )

    @property
    def supports_eplb(self) -> bool:
        return True

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply_monolithic(
            x,
            layer.w13_weight,
            layer.w2_weight,
            router_logits,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            num_expert_group=layer.num_expert_group,
            topk_group=layer.topk_group,
            e_score_correction_bias=layer.e_score_correction_bias,
            routed_scaling_factor=layer.routed_scaling_factor,
            routing_sink=layer.routing_sink,
            a1q_scale=x_scale,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        # W4A16 decode rows (SM12x B12X hybrid or SM100 CuTe DSL A16). The
        # kernel is synchronous: shared experts run outside it.
        if self.nvfp4_hybrid is not None:
            return self.nvfp4_hybrid(x, topk_weights, topk_ids)
        if self.cutedsl_a16 is not None:
            return self.cutedsl_a16(x, topk_weights, topk_ids)
        return self.apply_a4(
            layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
        )

    def apply_a4(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """The selected backend's call on all rows (W4A4 for W4A4 checkpoints)."""
        assert not self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


ModelOptNvFp4Config.FusedMoEMethodCls = ModelOptNvFp4FusedMoE
ModelOptNvFp4Config.KVCacheMethodCls = ModelOptKVCacheMethod


class ModelOptMxFp8Config(ModelOptQuantConfigBase):
    """Config class for ModelOpt MXFP8."""

    def __init__(
        self,
        is_checkpoint_mxfp8_serialized: bool,
        kv_cache_quant_algo: str | None,
        exclude_modules: list[str],
        moe_quant_algo: str | None = None,
    ) -> None:
        super().__init__(exclude_modules)
        self.quant_method = "MXFP8"
        self.is_checkpoint_mxfp8_serialized = is_checkpoint_mxfp8_serialized
        # MiniMax-M3.1 checkpoints keep MXFP8 linears but store routed experts
        # as compressed-tensors NVFP4 (`moe_quant_algo: NVFP4`).
        self.moe_quant_algo = moe_quant_algo

        if not is_checkpoint_mxfp8_serialized:
            raise ValueError(
                "MXFP8 quantization requires a serialized checkpoint. "
                "Dynamic quantization is not supported."
            )

        self.kv_cache_quant_algo = kv_cache_quant_algo

    def get_name(self) -> QuantizationMethods:
        return "modelopt_mxfp8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Marlin kernel supports MXFP8 on SM80+
        return 80

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        algo = cls._extract_modelopt_quant_algo(hf_quant_cfg)
        if algo is not None and "MXFP8" in algo:
            return "modelopt_mxfp8"
        return None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ModelOptMxFp8Config":
        # MiniMax-style checkpoints tag `quant_method: "mxfp8"` + `ignored_layers`
        # (same on-disk format as ModelOpt MXFP8); normalize to the ModelOpt
        # schema and reuse the shared parser.
        if "quantization" not in config and not config.get("quant_algo"):
            moe_quant_algo = (config.get("moe_quant_algo") or "").upper() or None
            if moe_quant_algo is not None and (
                moe_quant_algo != "NVFP4"
                or config.get("moe_quant_format") != "nvfp4-pack-quantized"
                or config.get("group_size") != 16
            ):
                raise ValueError(
                    "Unsupported MXFP8 checkpoint MoE quantization: "
                    f"moe_quant_algo={config.get('moe_quant_algo')!r}, "
                    f"moe_quant_format={config.get('moe_quant_format')!r}, "
                    f"group_size={config.get('group_size')!r}."
                )
            config = {
                "quant_method": "modelopt",
                "quantization": {
                    "quant_algo": "MXFP8",
                    "kv_cache_quant_algo": config.get("kv_cache_quant_algo"),
                    "exclude_modules": config.get("ignored_layers", []) or [],
                    "moe_quant_algo": moe_quant_algo,
                },
            }
        return cast("ModelOptMxFp8Config", super().from_config(config))

    @classmethod
    def _from_config(
        cls,
        *,
        quant_method: str,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        original_config: dict[str, Any],
        **kwargs: Any,
    ) -> "ModelOptMxFp8Config":
        is_checkpoint_mxfp8_serialized = "MXFP8" in quant_method.upper()

        # For MXFP8, validate required fields in the config
        if is_checkpoint_mxfp8_serialized and "quantization" in original_config:
            quant_config = original_config["quantization"]
            required_fields = ["kv_cache_quant_algo", "exclude_modules"]
            missing_fields = [
                field for field in required_fields if field not in quant_config
            ]
            if missing_fields:
                raise ValueError(
                    f"MXFP8 quantization requires the following fields in "
                    f"hf_quant_config.json: {missing_fields}"
                )

        return cls(
            is_checkpoint_mxfp8_serialized,
            kv_cache_quant_method,
            exclude_modules,
            moe_quant_algo=original_config.get("quantization", {}).get(
                "moe_quant_algo"
            ),
        )

    def routed_expert_weight_key(self) -> QuantKey:
        """The weight format the routed experts are stored in.

        MXFP8, or NVFP4 (`moe_quant_algo: NVFP4`).
        """
        if self.moe_quant_algo != "NVFP4":
            return kMxfp8Static
        return kNvfp4Static

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if (
            self.moe_quant_algo == "NVFP4"
            and isinstance(layer, RoutedExperts)
            and not self.is_layer_excluded(prefix)
        ):
            from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
                CompressedTensorsW4A4Nvfp4MoEMethod,
            )

            # Nothing in the checkpoint says how its FC1 input was
            # quantized during QAT, so the model declares it.
            return CompressedTensorsW4A4Nvfp4MoEMethod(
                layer.moe_config,
                layer_name=prefix,
                activation_key=(layer.moe_config.qat_activation_key or kNvfp4Dynamic),
            )
        return super().get_quant_method(layer, prefix)


class ModelOptMxFp8FusedMoE(FusedMoEMethodBase):
    """FlashInfer TRTLLM MXFP8 block-scale MoE for ModelOpt checkpoints."""

    def __init__(
        self,
        quant_config: ModelOptMxFp8Config,
        moe_config: FusedMoEConfig,
    ) -> None:
        super().__init__(moe_config)
        self.weight_block_size = [1, MXFP8_BLOCK_SIZE]
        self.quant_config = quant_config
        assert self.quant_config.is_checkpoint_mxfp8_serialized

        self.mxfp8_backend, self.experts_cls = select_mxfp8_moe_backend(config=self.moe)

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        assert layer.intermediate_size_per_partition == intermediate_size_per_partition
        assert layer.hidden_size == hidden_size
        layer.orig_dtype = params_dtype

        if hidden_size % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(
                f"MXFP8 MoE requires hidden_size divisible by {MXFP8_BLOCK_SIZE}, "
                f"got {hidden_size}."
            )
        if intermediate_size_per_partition % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(
                "MXFP8 MoE requires intermediate_size_per_partition divisible by "
                f"{MXFP8_BLOCK_SIZE}, got {intermediate_size_per_partition}."
            )

        layer.num_experts = num_experts
        weight_loader = extra_weight_attrs.get("weight_loader")
        w13_num_shards = 2 if self.moe.is_act_and_mul else 1

        # GEMM 1 weights: [E, (2I or I), H]
        w13_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size,
                dtype=MXFP8_VALUE_DTYPE,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight", w13_weight)

        # GEMM 2 weights: [E, H, I]
        w2_weight = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=MXFP8_VALUE_DTYPE,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight", w2_weight)

        # Per-block (K=32) E8M0 scales.
        w13_weight_scale = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // MXFP8_BLOCK_SIZE,
                dtype=MXFP8_SCALE_DTYPE,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        w2_weight_scale = ModelWeightParameter(
            data=torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // MXFP8_BLOCK_SIZE,
                dtype=MXFP8_SCALE_DTYPE,
            ),
            input_dim=2,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        # Ensure the generic MoE weight-loader treats these as block scales.
        set_weight_attrs(
            layer.w13_weight_scale,
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
        )
        set_weight_attrs(
            layer.w2_weight_scale,
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
        )

    @staticmethod
    def _check_weight_dtypes(layer: torch.nn.Module) -> None:
        """Validate weight and scale dtypes before processing."""
        expected = {
            "w13_weight": MXFP8_VALUE_DTYPE,
            "w2_weight": MXFP8_VALUE_DTYPE,
            "w13_weight_scale": MXFP8_SCALE_DTYPE,
            "w2_weight_scale": MXFP8_SCALE_DTYPE,
        }
        for name, expected_dtype in expected.items():
            actual = getattr(layer, name).dtype
            if actual != expected_dtype:
                raise ValueError(
                    f"Expected {name} dtype {expected_dtype}, got {actual}."
                )

    def _dequant_mxfp8_weights_to_bf16(self, layer: RoutedExperts) -> None:
        """One-time MXFP8->BF16 weight dequant for the emulation path.

        On devices without a native MXFP8 MoE kernel (e.g. gfx942 / MI300),
        `Mxfp8EmulationTritonExperts` otherwise dequantizes every expert
        weight to BF16 on *every* forward step -- the dominant cost (conc1
        ~1.3 tok/s). Doing the dequant once here and replacing the MXFP8
        parameters with BF16 makes the MoE run exactly like a plain BF16
        checkpoint (full precision, no per-step dequant); SwiGLU-OAI is still
        applied by the experts' `activation()` override. The MXFP8 weights
        are freed by `replace_parameter` (BF16 is 2x their size; the small
        E8M0 scale tensors are left in place, unused).
        """
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
        )

        target_dtype = getattr(layer, "orig_dtype", torch.bfloat16)
        num_experts = layer.w13_weight.shape[0]

        # dequant_mxfp8_to_bf16 handles arbitrary leading dims (*x.shape[:-1]),
        # so dequant the whole [E, N, K] weight in one vectorized call.
        w13_bf16 = dequant_mxfp8_to_bf16(layer.w13_weight, layer.w13_weight_scale).to(
            target_dtype
        )
        w2_bf16 = dequant_mxfp8_to_bf16(layer.w2_weight, layer.w2_weight_scale).to(
            target_dtype
        )

        replace_parameter(layer, "w13_weight", w13_bf16)
        replace_parameter(layer, "w2_weight", w2_bf16)

        logger.info_once(
            "MXFP8->BF16 load-time dequant complete (%d experts/layer); MoE "
            "now runs in BF16 with no per-step dequant.",
            num_experts,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        # TODO(bnell): why is this required only for mxfp8?
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        layer._already_called_process_weights_after_loading = True

        self._check_weight_dtypes(layer)

        layer.weight_block_size = self.weight_block_size

        w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
            experts_cls=self.experts_cls,
            layer=layer,
            w13=layer.w13_weight,
            w2=layer.w2_weight,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w13_input_scale=None,
            w2_input_scale=None,
        )

        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight_scale", w2_scale)

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.moe_quant_config is not None
        assert self.experts_cls is not None
        self.moe_kernel = make_fp8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            fp8_backend=self.mxfp8_backend,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)
        self.moe_kernel.fused_experts.keep_constants(layer)

        # No native MXFP8 MoE kernel on this device (e.g. gfx942): the emulation
        # experts would dequant MXFP8->BF16 every forward step. Convert the
        # weights to BF16 once, here, so the MoE runs like a BF16 checkpoint.
        # Opt out (VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=0) to keep the 1-byte
        # MXFP8 weights and dequant per-step (~half the memory, much slower).
        if (
            self.mxfp8_backend == Fp8MoeBackend.EMULATION
            and envs.VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD
        ):
            self._dequant_mxfp8_weights_to_bf16(layer)

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return make_fp8_moe_quant_config(
            fp8_backend=self.mxfp8_backend,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a1_scale=None,
            a2_scale=None,
            block_shape=self.weight_block_size,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            layer=layer,
        )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply_monolithic(
            x,
            layer.w13_weight,
            layer.w2_weight,
            router_logits,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            num_expert_group=layer.num_expert_group,
            topk_group=layer.topk_group,
            e_score_correction_bias=layer.e_score_correction_bias,
            routed_scaling_factor=layer.routed_scaling_factor,
            routing_sink=layer.routing_sink,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert not self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


# Register the method classes for ModelOptMxFp8Config
ModelOptMxFp8Config.FusedMoEMethodCls = ModelOptMxFp8FusedMoE
ModelOptMxFp8Config.KVCacheMethodCls = ModelOptKVCacheMethod


class ModelOptInt8Config(ModelOptQuantConfigBase):
    """Config class for ModelOpt INT8_PB_WO (per-block INT8 weight-only)."""

    def __init__(
        self,
        group_size: int,
        kv_cache_quant_algo: str | None,
        exclude_modules: list[str],
    ) -> None:
        super().__init__(exclude_modules)
        self.quant_method = "INT8_PB_WO"
        self.group_size = group_size
        self.kv_cache_quant_algo = kv_cache_quant_algo

    def layer_group_size(self, prefix: str) -> int:
        return self.group_size

    def get_name(self) -> QuantizationMethods:
        return "modelopt_int8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        # Marlin and Humming serve int8 weight groups from Turing (SM75) up.
        return 75

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) == "INT8_PB_WO":
            return "modelopt_int8"
        return None

    @classmethod
    def _from_config(
        cls,
        *,
        quant_method: str,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        original_config: dict[str, Any],
        group_size: int | None,
        **kwargs: Any,
    ) -> "ModelOptInt8Config":
        supported = algos_owned_by("modelopt_int8")
        if quant_method not in supported:
            raise ValueError(
                f"Unsupported ModelOpt INT8 quant_algo: {quant_method}. "
                f"Supported: {' / '.join(supported)}."
            )
        if not group_size:
            raise ValueError("ModelOpt INT8_PB_WO requires a group_size.")
        return cls(group_size, kv_cache_quant_method, exclude_modules)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            return ModelOptInt8PbWoMoEMethod(self.group_size, layer.moe_config)
        return super().get_quant_method(layer, prefix)


ModelOptInt8Config.KVCacheMethodCls = ModelOptKVCacheMethod


@triton.jit
def _nvfp4_embedding_kernel(
    ids_ptr,
    packed_ptr,
    scale_ptr,
    global_scale_ptr,
    out_ptr,
    hidden,
    packed_stride,
    scale_stride,
    BLOCK: tl.constexpr,
):
    """Gather NVFP4 rows by token id and dequantize them in one pass."""
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < hidden
    tid = tl.load(ids_ptr + row).to(tl.int64)

    byte = tl.load(packed_ptr + tid * packed_stride + col // 2, mask=mask, other=0)
    code = (byte.to(tl.int32) >> ((col % 2) * 4)) & 0xF
    # e2m1: exponent bits 2:1, mantissa bit 0, bias 1; exponent 0 is subnormal.
    exp = (code >> 1) & 0x3
    man = (code & 0x1).to(tl.float32)
    pow2 = ((exp + 126) << 23).to(tl.float32, bitcast=True)
    value = tl.where(exp == 0, man * 0.5, (1.0 + man * 0.5) * pow2)
    value = tl.where(code >= 8, -value, value)

    # e4m3fn block scale, decoded by hand so pre-fp8 GPUs work too.
    s = tl.load(scale_ptr + tid * scale_stride + col // 16, mask=mask, other=0)
    s = s.to(tl.int32)
    s_exp = (s >> 3) & 0xF
    s_man = (s & 0x7).to(tl.float32)
    s_pow2 = ((s_exp + 120) << 23).to(tl.float32, bitcast=True)
    scale = tl.where(s_exp == 0, s_man * 0.001953125, (1.0 + s_man * 0.125) * s_pow2)
    scale = tl.where((s & 0x80) != 0, -scale, scale)

    scale = scale * tl.load(global_scale_ptr)
    out = value * scale
    tl.store(out_ptr + row * hidden + col, out.to(out_ptr.dtype.element_ty), mask=mask)


def _nvfp4_embedding_triton(
    layer: torch.nn.Module, ids: torch.Tensor, hidden: int
) -> torch.Tensor:
    out = torch.empty(ids.numel(), hidden, dtype=layer.output_dtype, device=ids.device)
    if ids.numel() == 0:
        return out
    block = min(triton.next_power_of_2(hidden), 1024)
    _nvfp4_embedding_kernel[(ids.numel(), triton.cdiv(hidden, block))](
        ids,
        layer.weight,
        layer.weight_scale.view(torch.uint8),
        layer.weight_scale_2,
        out,
        hidden,
        layer.weight.stride(0),
        layer.weight_scale.stride(0),
        BLOCK=block,
    )
    return out


_NVFP4_EMBEDDING_TIED = (
    "NVFP4 embeddings cannot be tied to an LM head; quantize the LM head separately"
)


class ModelOptNvFp4EmbeddingMethod(QuantizeMethodBase):
    """W4A16 NVFP4 token embedding.

    Weights use the ModelOpt NVFP4 layout: two e2m1 values per byte (low nibble
    first), one e4m3 scale per 16 values and a per-tensor fp32 scale. A lookup
    gathers the packed rows and dequantizes only those.
    """

    # Post-load processing only builds a constant lookup table.
    supports_pre_processed_weights = True

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if input_size_per_partition % 16:
            raise ValueError("NVFP4 embedding requires a hidden size divisible by 16")
        rows = sum(output_partition_sizes)
        weight = torch.nn.Parameter(
            torch.empty(rows, input_size_per_partition // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        weight_scale = torch.nn.Parameter(
            torch.empty(
                rows, input_size_per_partition // 16, dtype=torch.float8_e4m3fn
            ),
            requires_grad=False,
        )
        weight_scale_2 = torch.nn.Parameter(
            torch.empty(1, dtype=torch.float32), requires_grad=False
        )
        for name, param in (
            ("weight", weight),
            ("weight_scale", weight_scale),
            ("weight_scale_2", weight_scale_2),
        ):
            if param.ndim == 2:
                set_weight_attrs(param, {"output_dim": 0})
            set_weight_attrs(param, extra_weight_attrs)
            layer.register_parameter(name, param)
        layer.output_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # A fixed dtype: reloads run without the loader's default dtype.
        e2m1 = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            dtype=torch.float32,
            device=layer.weight.device,
        )
        refill_derived(layer, "e2m1_lut", torch.cat((e2m1, -e2m1)))

    def apply(self, layer, x, bias=None):
        # Reached only when a model uses the embedding as its LM head.
        raise NotImplementedError(_NVFP4_EMBEDDING_TIED)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and input_.device.type != "cpu":
            hidden = layer.weight.shape[1] * 2
            ids = input_.reshape(-1).contiguous()
            out = _nvfp4_embedding_triton(layer, ids, hidden)
            return out.view(*input_.shape, hidden)
        packed = layer.weight[input_]
        scale = layer.weight_scale[input_].float() * layer.weight_scale_2
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
        values = layer.e2m1_lut[codes.int()].unflatten(-1, (-1, 16))
        return (values * scale.unsqueeze(-1)).flatten(-2).to(layer.output_dtype)


class ModelOptInt8PbWoMoEMethod(FusedMoEMethodBase):
    """INT8_PB_WO routed experts on the shared WNA16 MoE oracle.

    Each expert loads ModelOpt's int8 `weight` and its `weight_scale`; the
    weights pack on load into the oracle's layout (uint8b128, four per int32
    along K). The steps mirror a per-QuantKey MoE scheme (setup in `__init__`,
    `create_weights`, `process_weights_after_loading`,
    `get_fused_moe_quant_config`), so this maps onto one for `kInt8Static`.
    """

    def __init__(self, group_size: int, moe: FusedMoEConfig):
        super().__init__(moe)
        if not current_platform.is_cuda():
            raise NotImplementedError(
                "ModelOpt INT8_PB_WO MoE experts are validated on NVIDIA GPUs only"
            )
        self.weight_format = WNA16WeightFormat(num_bits=8, group_size=group_size)
        self.backend, self.experts_cls = select_wna16_moe_backend(
            config=moe,
            weight_key=QuantKey(
                scalar_types.uint8b128, kInt8StaticGroupScale, symmetric=True
            ),
            quant_config=self.weight_format,
            may_have_zp=False,
            may_have_bias=False,
            allow_tile_padding=True,
        )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if self.moe.has_bias:
            raise NotImplementedError("ModelOpt INT8_PB_WO experts with biases")
        group_size = self.weight_format.group_size
        if hidden_size % group_size or intermediate_size_per_partition % group_size:
            raise ValueError(
                f"INT8_PB_WO experts need hidden_size ({hidden_size}) and the "
                "intermediate size per partition "
                f"({intermediate_size_per_partition}) divisible by group_size "
                f"({group_size}); use another TP size or expert parallelism."
            )
        load = extra_weight_attrs["weight_loader"]

        def load_packed(param, loaded_weight, *args, **kwargs):
            return load(param, _pack_int8_pb_wo(loaded_weight), *args, **kwargs)

        # Group scales load like ModelOpt MXFP8's block scales, not per tensor.
        scale = {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
        packed = {"weight_loader": load_packed}
        w13 = (2 if self.moe.is_act_and_mul else 1) * intermediate_size_per_partition
        for name, shape, dtype, attrs in (
            ("w13_weight", (w13, hidden_size // 4), torch.int32, packed),
            (
                "w2_weight",
                (hidden_size, intermediate_size_per_partition // 4),
                torch.int32,
                packed,
            ),
            ("w13_weight_scale", (w13, hidden_size // group_size), params_dtype, scale),
            (
                "w2_weight_scale",
                (hidden_size, intermediate_size_per_partition // group_size),
                params_dtype,
                scale,
            ),
        ):
            param = torch.nn.Parameter(
                torch.ones(num_experts, *shape, dtype=dtype), requires_grad=False
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs | attrs)

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        converted = convert_to_wna16_moe_kernel_format(
            backend=self.backend,
            layer=layer,
            quant_config=self.weight_format,
            w13=layer.w13_weight,
            w2=layer.w2_weight,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
        )
        if converted is not None:
            names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
            for name, value in zip(names, converted[:4]):
                replace_parameter(layer, name, value)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_wna16_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            backend=self.backend,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        swiglu = {
            "gemm1_alpha": getattr(layer, "swiglu_alpha", None),
            "gemm1_beta": getattr(layer, "swiglu_beta", None),
            "gemm1_clamp_limit": getattr(layer, "swiglu_limit", None),
        }
        if self.backend == WNA16MoEBackend.HUMMING:
            from vllm.model_executor.layers.quantization.utils.humming import (
                get_humming_moe_quant_config,
            )

            return get_humming_moe_quant_config(layer, **swiglu)
        return make_wna16_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            group_size=self.weight_format.group_size,
            num_bits=self.weight_format.num_bits,
            **swiglu,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


# ModelOpt can name a MoE's routed projections on the MoE module itself
# ("...moe.gate_proj") instead of on vLLM's "...moe.experts".
_ROUTED_PROJECTIONS = ("gate_proj", "up_proj", "down_proj", "gate_up_proj")


class ModelOptMixedPrecisionConfig(ModelOptQuantConfigBase):
    """Config class for ModelOpt MIXED_PRECISION.

    Supports checkpoints where different layers use different quantization
    algorithms (e.g., FP8 for dense layers and NVFP4 for MoE experts).
    The per-layer algorithm is specified in the `quantized_layers` dict
    inside `config.json`'s `quantization_config` (preferred) or the
    legacy `hf_quant_config.json`.
    """

    def __init__(
        self,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        quantized_layers: dict[str, dict[str, Any]],
        fp8_config: ModelOptFp8Config,
        nvfp4_config: ModelOptNvFp4Config,
        w4a16_nvfp4_config: ModelOptNvFp4Config,
        mxfp8_config: ModelOptMxFp8Config,
        uniform_recipe: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(exclude_modules)
        self.kv_cache_quant_method = kv_cache_quant_method
        # A top-level PRQ recipe: every linear and routed-experts layer that
        # exclude_modules does not name uses it.
        self.uniform_recipe = uniform_recipe
        # Old NRV names of PRQ formats resolve to their PRQ names here, before
        # any lookup compares entries.
        quantized_layers = {
            prefix: (
                {**recipe, "quant_algo": prq_quant_algo(recipe["quant_algo"])}
                if "quant_algo" in recipe
                else recipe
            )
            for prefix, recipe in quantized_layers.items()
        }
        self.quantized_layers = quantized_layers
        # Skips the per-layer mixed-format scan when no layer is PRQ.
        self.has_prq = uniform_recipe is not None
        if uniform_recipe is not None:
            prq_recipe(uniform_recipe, "the top-level quantization config")
        for prefix, recipe in quantized_layers.items():
            codec = recipe.get("quant_algo", "").lower()
            if codec in B12X_BLOCK_CODECS and any(
                recipe.get(key) != value
                for key, value in {
                    "group_size": B12X_BLOCK_CODECS[codec][0],
                    "block_payload_bytes": B12X_BLOCK_CODECS[codec][1],
                    "packing": "ggml",
                }.items()
            ):
                raise ValueError(
                    f"unsupported {codec.upper()} block contract for {prefix}: {recipe}"
                )
            encoding = recipe.get("weight_scale_encoding")
            if encoding is not None and (
                encoding not in CSF_SCALE_ENCODINGS
                or codec not in ("nvfp4", "w4a16_nvfp4")
            ):
                raise ValueError(
                    f"unsupported weight_scale_encoding for {prefix}: {recipe}"
                )
            if codec.upper() in PRQ_QUANT_ALGOS:
                prq_recipe(recipe, prefix)
                self.has_prq = True
        self.fp8_config = fp8_config
        self.nvfp4_config = nvfp4_config
        self.w4a16_nvfp4_config = w4a16_nvfp4_config
        self.mxfp8_config = mxfp8_config

        block_sizes = {
            int(layer_info.get("group_size", 128))
            for layer_info in quantized_layers.values()
            if layer_info.get("quant_algo", "").upper() in _BLOCK_FP8_MOE_ALGOS
        }
        if len(block_sizes) > 1:
            raise ValueError(
                "MIXED_PRECISION currently requires all block-FP8 MoE layers "
                f"to use one group_size, got {sorted(block_sizes)}."
            )
        block_size = next(iter(block_sizes), 128)
        self.fp8_block_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[block_size, block_size],
        )

    def has_blocked_weights(self) -> bool:
        # Same gate as ModelOptFp8Config.has_blocked_weights, resolved per
        # layer: "+quant_fp8" must be on as soon as any layer is block-scaled.
        return any(
            info.get("quant_algo", "").upper() in _BLOCK_FP8_MOE_ALGOS
            for info in self.quantized_layers.values()
        )

    @property
    def int8_pb_wo_config(self) -> "ModelOptMixedPrecisionConfig":
        # Each INT8_PB_WO layer declares its own group_size (e.g. 16 and 32 side
        # by side), so resolve() asks this config, which owns the per-layer map.
        return self

    def layer_group_size(self, prefix: str) -> int | None:
        return self._resolve_layer_field(prefix, "group_size")

    def get_name(self) -> QuantizationMethods:
        return "modelopt_mixed"

    def get_checkpoint_weight_mapper(self) -> WeightsMapper:  # type: ignore[override]
        """Pair CSF scale streams, on top of the usual name mappings."""
        mapper = super().get_checkpoint_weight_mapper()
        encodings = {
            encoding
            for info in self.quantized_layers.values()
            if (encoding := info.get("weight_scale_encoding")) is not None
        }
        if not encodings:
            return mapper
        transform = csf_weights_transform(encodings)
        return mapper | WeightsMapper(weights_transforms=[transform])

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        # Turing and up (SM75+): NVFP4 routed experts run via Marlin W4A16
        # (SM75+), FP8 weight-only dense via MarlinFP8 (cc>=7.5), and FP8 MoE,
        # if present, via Marlin (TritonExperts gates its FP8 schemes behind
        # supports_fp8(), cc>=89). None of these paths require native FP8 tensor
        # cores, so SM75 is sufficient. Validated end-to-end on a Tesla T4
        # (SM75) and A100 (SM80). Pairs with the FlashInfer attention SM80
        # lower bound so SM75 auto-selects a supported attention backend.
        return 75

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        algo = cls._extract_modelopt_quant_algo(hf_quant_cfg)
        if algo == "MIXED_PRECISION" or algo in PRQ_QUANT_ALGOS:
            return "modelopt_mixed"
        return None

    @classmethod
    def _from_config(
        cls,
        *,
        quant_method: str,
        kv_cache_quant_method: str | None,
        exclude_modules: list[str],
        original_config: dict[str, Any],
        group_size: int | None,
        **kwargs: Any,
    ) -> "ModelOptMixedPrecisionConfig":
        quantization_args = original_config.get("_online_quantization_args")
        uniform_recipe = None
        if quant_method in PRQ_QUANT_ALGOS:
            # ModelOpt writes a uniform PRQ recipe at the top level, without
            # quantized_layers.
            uniform_recipe = {"quant_algo": quant_method, "group_size": group_size}
            # Recipe fields beside quant_algo get the checks of a
            # MIXED_PRECISION entry (prq_recipe), so unsupported values fail.
            top = original_config.get("quantization", original_config)
            for key in ("scale_kind", "seed_decode_codebook", "moe_w2_group_size"):
                if key in top:
                    uniform_recipe[key] = top[key]
            quantized_layers = {}
        elif "quantization" in original_config:
            quantized_layers = original_config["quantization"].get(
                "quantized_layers", {}
            )
        else:
            quantized_layers = original_config.get("quantized_layers", {})

        if not quantized_layers and uniform_recipe is None:
            raise ValueError(
                "MIXED_PRECISION quant_algo requires a non-empty "
                "'quantized_layers' mapping in the quantization config."
            )

        # Determine group_size from the first NVFP4-family entry if not
        # provided. Both NVFP4 (W4A4) and W4A16_NVFP4 share the same packing
        # + group-size convention; either entry resolves the value.
        if group_size is None:
            for layer_info in quantized_layers.values():
                if layer_info.get("quant_algo", "").upper() in (
                    "NVFP4",
                    "W4A16_NVFP4",
                ):
                    group_size = layer_info.get("group_size", 16)
                    break
        if group_size is None:
            group_size = 16

        fp8_config = ModelOptFp8Config(
            quant_method="FP8",
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=kv_cache_quant_method,
            exclude_modules=[],
        )
        nvfp4_config = ModelOptNvFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_method,
            exclude_modules=[],
            group_size=group_size,
            quantization_args=quantization_args,
        )
        # Sibling config for layers that declare quant_algo: "W4A16_NVFP4".
        # get_quant_method resolves this sub-config to the (kNvfp4Static, None)
        # QuantSpec (W4A16) for the generic ModelOptLinearMethod. The MoE side
        # reads quant_config.quant_method == "W4A16_NVFP4" to set use_a16 →
        # Marlin backend in ModelOptNvFp4FusedMoE.__init__.
        w4a16_nvfp4_config = ModelOptNvFp4Config(
            quant_method="W4A16_NVFP4",
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_method,
            exclude_modules=[],
            group_size=group_size,
            quantization_args=quantization_args,
        )

        mxfp8_config = ModelOptMxFp8Config(
            is_checkpoint_mxfp8_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_method,
            exclude_modules=[],
        )

        return cls(
            kv_cache_quant_method=kv_cache_quant_method,
            exclude_modules=exclude_modules,
            quantized_layers=quantized_layers,
            fp8_config=fp8_config,
            nvfp4_config=nvfp4_config,
            w4a16_nvfp4_config=w4a16_nvfp4_config,
            mxfp8_config=mxfp8_config,
            uniform_recipe=uniform_recipe,
        )

    def _has_own_recipe(self, prefix: str) -> bool:
        """Whether `quantized_layers` has an entry for this module or for its
        own children (per-expert projections of a routed-experts module). For
        routed experts (`...experts`), ModelOpt may also name the projections
        on the parent module (`...moe.gate_proj`, `...moe.up_proj`)."""
        if self.uniform_recipe is not None:
            return True
        if any(
            key == candidate or key.startswith(candidate + ".")
            for candidate in self._quantized_layer_prefix_candidates(prefix)
            for key in self.quantized_layers
        ):
            return True
        if not prefix.endswith(".experts"):
            return False
        parent = prefix.rsplit(".experts", 1)[0]
        return any(
            f"{candidate}.{projection}" in self.quantized_layers
            for candidate in self._quantized_layer_prefix_candidates(parent)
            for projection in _ROUTED_PROJECTIONS
        )

    def get_linear_format(self, prefix: str) -> Hashable:
        """The layer's `quantized_layers` entry; None for unquantized layers."""
        if self.is_layer_excluded(prefix):
            return None
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            if candidate in self.quantized_layers:
                info = self.quantized_layers[candidate]
                return tuple(sorted((key, str(value)) for key, value in info.items()))
        if self.uniform_recipe is not None:
            return tuple(
                sorted((key, str(value)) for key, value in self.uniform_recipe.items())
            )
        return None

    def _resolve_quant_algo(self, prefix: str) -> str | None:
        """Look up the upper-cased quant_algo for a vLLM-side layer prefix, or
        *None* if the prefix is not found."""
        return self._resolve_layer_field(prefix, "quant_algo")

    def _resolve_layer_field(self, prefix: str, field: str, default: Any = None) -> Any:
        """Look up a `quantized_layers` field for a vLLM-side layer prefix.

        Tries three strategies in order:
        1. Direct lookup in `quantized_layers`.
        2. Packed/fused-layer lookup (unfuse via `packed_modules_mapping`).
        3. Prefix-based lookup for RoutedExperts (any child key starts with
           `prefix + "."`).

        Returns the field's value (upper-cased if a string), or *None* if the
        prefix is not found. An entry that lacks the field gives *default*, so
        fused shards that omit a defaulted field match shards that state it.
        """

        def value(info: dict[str, Any]) -> Any:
            v = info.get(field, default)
            return v.upper() if isinstance(v, str) else v

        # 1. Direct lookup
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            if candidate in self.quantized_layers:
                return value(self.quantized_layers[candidate])

        # 2. Packed / fused layer lookup
        proj_name = prefix.rsplit(".", 1)[-1]
        if self.packed_modules_mapping and proj_name in self.packed_modules_mapping:
            values: set[Any] = set()
            base = prefix.rsplit(".", 1)[0]
            for base_candidate in self._quantized_layer_prefix_candidates(base):
                for shard_name in self.packed_modules_mapping[proj_name]:
                    shard_prefix = f"{base_candidate}.{shard_name}"
                    if shard_prefix in self.quantized_layers:
                        values.add(value(self.quantized_layers[shard_prefix]))
            if len(values) == 1:
                return values.pop()
            if len(values) > 1:
                raise ValueError(
                    f"Mixed {field} within fused layer {prefix}: "
                    f"{values}. All shards must use the same quantization."
                )

        # 3. Prefix-based lookup (for RoutedExperts / parent modules)
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            prefix_dot = candidate + "."
            for key, info in self.quantized_layers.items():
                if key.startswith(prefix_dot):
                    return value(info)

        # RoutedExperts expert prefix is e.g. "...moe.experts", while ModelOpt's
        # quantized_layers entries use "...moe.gate_proj" / "...moe.up_proj".
        if prefix.endswith(".experts"):
            parent = prefix.rsplit(".experts", 1)[0]
            # Prefer the routed projection names over siblings such as
            # "...moe.shared_experts.*".
            for candidate in self._quantized_layer_prefix_candidates(parent):
                for projection in _ROUTED_PROJECTIONS:
                    key = f"{candidate}.{projection}"
                    if key in self.quantized_layers:
                        return value(self.quantized_layers[key])
            for key, info in self.quantized_layers.items():
                if key.startswith(parent + "."):
                    return value(info)

        # 4. Parent-prefix fallback for fused projections whose config lists
        # shard names instead of vLLM's packed module name.
        fused_projection_shards = {
            "qkv_proj": ("q_proj", "k_proj", "v_proj"),
            "gate_up_proj": ("gate_proj", "up_proj"),
        }
        shard_names = fused_projection_shards.get(proj_name)
        if shard_names is not None:
            for candidate in self._quantized_layer_prefix_candidates(prefix):
                parent_dot = candidate.rsplit(".", 1)[0] + "."
                shard_values: set[Any] = set()
                for shard_name in shard_names:
                    shard_prefix = f"{parent_dot}{shard_name}"
                    if shard_prefix in self.quantized_layers:
                        shard_values.add(value(self.quantized_layers[shard_prefix]))
                if len(shard_values) == 1:
                    return shard_values.pop()
                if len(shard_values) > 1:
                    raise ValueError(
                        f"Mixed {field} within fused layer {prefix}: "
                        f"{shard_values}. All shards must use the same quantization."
                    )

        if self.uniform_recipe is not None:
            return value(self.uniform_recipe)
        return None

    def _int8_pb_wo_experts_group_size(
        self, prefix: str, quant_algo: str | None
    ) -> int | None:
        """The group size of INT8_PB_WO routed experts, or None if they are not.

        One kernel serves every expert and projection of a MoE layer, so if
        any of them is INT8_PB_WO, all must be, with one group size.
        """
        entries = {
            (str(info.get("quant_algo")).upper(), info.get("group_size"))
            for candidate in self._quantized_layer_prefix_candidates(prefix)
            for key, info in self.quantized_layers.items()
            if key.startswith(candidate + ".")
        }
        if not entries and quant_algo == "INT8_PB_WO":
            entries = {(quant_algo, self._resolve_layer_field(prefix, "group_size"))}
        if all(algo != "INT8_PB_WO" for algo, _ in entries):
            return None
        if len(entries) == 1:
            ((_, group_size),) = entries
            if group_size:
                return group_size
        raise ValueError(
            f"INT8_PB_WO routed experts {prefix} need one quant_algo and "
            f"group_size for every expert and projection, got "
            f"{sorted(entries, key=str)}."
        )

    @staticmethod
    def _quantized_layer_prefix_candidates(prefix: str) -> tuple[str, ...]:
        candidates = [prefix]

        if prefix.endswith(".lm_head"):
            candidates.append("lm_head")

        if prefix.startswith("language_model.model."):
            candidates.append(
                "model.language_model." + prefix[len("language_model.model.") :]
            )
        elif prefix.startswith("model.language_model."):
            candidates.append(
                "language_model.model." + prefix[len("model.language_model.") :]
            )

        return tuple(dict.fromkeys(candidates))

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        """Return quantize-method based on layer."""
        # KV-cache quantization
        if isinstance(layer, Attention):
            if self.kv_cache_quant_method:
                return ModelOptKVCacheMethod(self)
            return None

        # Excluded layers
        if self.is_layer_excluded(prefix):
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                return UnquantizedLinearMethod()
            return None

        quant_algo = self._resolve_quant_algo(prefix)
        if self.uniform_recipe is not None and not isinstance(
            layer, (LinearBase, RoutedExperts)
        ):
            quant_algo = None  # embeddings and other layers stay unquantized

        if (
            quant_algo in PRQ_QUANT_ALGOS
            and isinstance(layer, RoutedExperts)
            and not self._has_own_recipe(prefix)
        ):
            # A sibling's PRQ recipe (e.g. shared experts) is not one for the
            # routed experts: without their own entry they stay unquantized.
            quant_algo = None

        if self.has_prq and isinstance(layer, RoutedExperts):
            # One routed method serves every expert: a PRQ expert entry cannot
            # sit beside entries of another format (or an entry without one),
            # whichever entry the lookup above found first.
            found = {str(quant_algo).upper()} if quant_algo is not None else set()
            algos = found | {
                str(info.get("quant_algo")).upper()
                for c in self._quantized_layer_prefix_candidates(prefix)
                for key, info in self.quantized_layers.items()
                # An explicit module entry without a format counts as one.
                if key == c or key.startswith(c + ".")
            }
            # Routed projections named on the MoE module count too.
            if prefix.endswith(".experts"):
                parent = prefix.rsplit(".experts", 1)[0]
                algos |= {
                    str(self.quantized_layers[key].get("quant_algo")).upper()
                    for c in self._quantized_layer_prefix_candidates(parent)
                    for p in _ROUTED_PROJECTIONS
                    if (key := f"{c}.{p}") in self.quantized_layers
                }
            if len(algos) > 1 and algos & set(PRQ_QUANT_ALGOS):
                raise ValueError(f"Mixed quant_algo within {prefix}: {sorted(algos)}")

        if quant_algo in PRQ_QUANT_ALGOS:
            from .modelopt_prq import ModelOptPrqMoEMethod, prq_linear_method

            fields = (
                "quant_algo",
                "group_size",
                "moe_w2_group_size",
                "seed_decode_codebook",
                "scale_kind",
            )
            # An omitted scale_kind means direct group scales, and an omitted
            # PRQ1 codebook means dual32: fused shards that omit them match
            # shards that state the default.
            defaults = {"scale_kind": "direct"}
            if quant_algo == "PRQ1":
                defaults["seed_decode_codebook"] = "dual32"
            entry = {
                f: self._resolve_layer_field(prefix, f, defaults.get(f)) for f in fields
            }
            recipe = prq_recipe(
                {f: v for f, v in entry.items() if v is not None}, prefix
            )
            if isinstance(layer, RoutedExperts):
                # One routed plan serves every expert and projection: every
                # entry (per expert, or named on the MoE module) must give the
                # same recipe (format, group sizes, PRQ1 codebook), not only the
                # one the lookup above found.
                entries = [
                    info
                    for c in self._quantized_layer_prefix_candidates(prefix)
                    for key, info in self.quantized_layers.items()
                    if key.startswith(c + ".")
                ]
                if prefix.endswith(".experts"):
                    parent = prefix.rsplit(".experts", 1)[0]
                    entries += [
                        self.quantized_layers[key]
                        for c in self._quantized_layer_prefix_candidates(parent)
                        for p in _ROUTED_PROJECTIONS
                        if (key := f"{c}.{p}") in self.quantized_layers
                    ]
                recipes = {recipe} | {prq_recipe(dict(i), prefix) for i in entries}
                if len(recipes) > 1:
                    raise ValueError(
                        f"Mixed PRQ recipes within {prefix}: "
                        f"{sorted(map(str, recipes))}"
                    )
                return ModelOptPrqMoEMethod(layer.moe_config, recipe, prefix=prefix)
            if isinstance(layer, LinearBase):
                return prq_linear_method(recipe, prefix)
            raise ValueError(
                f"{quant_algo} requires a linear or routed experts: {prefix}"
            )

        if quant_algo is not None and quant_algo.lower() in B12X_BLOCK_CODECS:
            from .modelopt_block_quant import (
                ModelOptBlockQuantLinearMethod,
                ModelOptBlockQuantMoEMethod,
            )

            if isinstance(layer, RoutedExperts):
                return ModelOptBlockQuantMoEMethod(
                    layer.moe_config, codec=quant_algo.lower()
                )
            if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
                return ModelOptBlockQuantLinearMethod(codec=quant_algo.lower())
            raise ValueError(
                f"{quant_algo} requires a linear, embedding or routed experts"
            )

        if (
            quant_algo == "W4A16_NVFP4"
            and isinstance(layer, VocabParallelEmbedding)
            and not isinstance(layer, ParallelLMHead)
        ):
            model_config = getattr(
                get_current_vllm_config_or_none(), "model_config", None
            )
            # The language model ties according to its own (text) config.
            if model_config is not None and getattr(
                model_config.hf_text_config, "tie_word_embeddings", False
            ):
                raise ValueError(_NVFP4_EMBEDDING_TIED)
            return ModelOptNvFp4EmbeddingMethod()

        if isinstance(layer, (LinearBase, ParallelLMHead)):
            # Per-prefix algo -> its sub-config, then the generic linear method.
            # resolve() reads group_size off whichever sub-config it is handed.
            # Read-only — never write back, or a linear-only change leaks into
            # the MoE method that shares the sub-config.
            if quant_algo is None or quant_algo not in LINEAR_ALGOS:
                # Layer not in quantized_layers — leave unquantized
                return UnquantizedLinearMethod()
            _, subcfg_attr = LINEAR_ALGOS[quant_algo]
            return build_linear_method(getattr(self, subcfg_attr), quant_algo, prefix)

        if isinstance(layer, RoutedExperts):
            group_size = self._int8_pb_wo_experts_group_size(prefix, quant_algo)
            if group_size is not None:
                return ModelOptInt8PbWoMoEMethod(group_size, layer.moe_config)
            if quant_algo in _BLOCK_FP8_MOE_ALGOS:
                return Fp8MoEMethod(self.fp8_block_config, layer)
            if quant_algo == "FP8":
                return ModelOptFp8MoEMethod(
                    quant_config=self.fp8_config,
                    moe_config=layer.moe_config,
                )
            if quant_algo == "NVFP4":
                return ModelOptNvFp4FusedMoE(
                    quant_config=self.nvfp4_config,
                    moe_config=layer.moe_config,
                    scale_encoding=self._resolve_layer_field(
                        prefix, "weight_scale_encoding"
                    ),
                )
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4FusedMoE(
                    quant_config=self.w4a16_nvfp4_config,
                    moe_config=layer.moe_config,
                    scale_encoding=self._resolve_layer_field(
                        prefix, "weight_scale_encoding"
                    ),
                )
            if quant_algo == "MXFP8":
                return ModelOptMxFp8FusedMoE(
                    quant_config=self.mxfp8_config,
                    moe_config=layer.moe_config,
                )
            return None

        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper):
        super().apply_vllm_mapper(hf_to_vllm_mapper)
        if self.quantized_layers:
            self.quantized_layers = hf_to_vllm_mapper.apply_dict(self.quantized_layers)


# ===========================================================================
# Generic QuantKey-driven linear method
#
# ``ModelOptLinearMethod`` serves every ModelOpt linear format. It composes a
# per-QuantKey weight scheme + activation scheme (the ``QuantSpec`` pair that
# ``resolve`` produces from the checkpoint's quant_algo), runs a fixed
# create/process lifecycle, selects the kernel from the pair, and applies.
#
# Adding a format:
#   * Composes as a (weight, activation) key pair -> add a QuantKeyScheme per
#     new key to SCHEME_FOR, plus a resolve() row returning the QuantSpec. No
#     new method class; this is how every current format is built.
#   * Needs format-wide state but the same lifecycle -> also return a
#     FormatScheme subclass from that resolve() row (extra_weights / pre_process
#     / post_process hooks).
#   * Needs a different lifecycle entirely -> write a LinearMethodBase and
#     register it in LINEAR_METHOD_BUILDERS by algo.
#   In all cases accept the algo in the owning config's quant_method validation,
#   so get_quant_method can dispatch it.
# ===========================================================================


class Role(Enum):
    WEIGHT = "weight"
    ACT = "activation"


WEIGHT = Role.WEIGHT
ACT = Role.ACT


@dataclass(frozen=True, slots=True)
class CkptCtx:
    """Per-checkpoint facts a QuantKey cannot carry."""

    group_size: int | None = None
    scale_block_size: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class RuntimeDtypes:
    """Runtime/model dtypes kernels need — format-agnostic."""

    input_dtype: torch.dtype
    out_dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class Shapes:
    """Layer geometry from create_weights args."""

    output_partition_sizes: list[int]
    input_size_per_partition: int
    params_dtype: torch.dtype

    @property
    def output_size_per_partition(self) -> int:
        return sum(self.output_partition_sizes)

    @property
    def num_partitions(self) -> int:
        return len(self.output_partition_sizes)


class QuantKeyScheme:
    """One scheme per QuantKey. Selected by key *content*; the base supplies the
    `role` from the slot it fills the key into (wkey->WEIGHT, akey->ACT).

    Every scheme branches on `role` explicitly and `reject`s any role it has
    not validated — never falling through to the wrong role's registration,
    which would allocate the wrong parameters and produce garbage silently.
    """

    key: QuantKey

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        raise NotImplementedError

    def process(self, layer, role) -> None:
        pass

    @staticmethod
    def reject(role) -> None:
        raise NotImplementedError(
            f"role {role!r} not validated for this QuantKey scheme"
        )

    @staticmethod
    def register_params(layer, name, shape, dtype, cls, wl, *, init=None, **dims):
        p = cls(data=torch.empty(shape, dtype=dtype), weight_loader=wl, **dims)
        if init is not None:
            p.data.fill_(init)
        layer.register_parameter(name, p)


# Relative spread of the shards' weight_scale_2 tolerated in one fused NVFP4 GEMM.
NVFP4_GLOBAL_SCALE_RTOL = 1e-6


def check_shared_nvfp4_weight_global_scale(
    layer: torch.nn.Module, weight_global_scale: torch.Tensor
) -> None:
    """A fused NVFP4 GEMM applies one global weight scale, the max over its shards.
    A shard quantized with a smaller global scale then runs with its weights
    scaled up by max / its own scale, so exporters must share the amax (and so
    weight_scale_2) across the shards of a fused layer. Existing fused checkpoints
    keep loading with a warning; layers that set
    `requires_shared_weight_global_scale` (the Mamba2 in_proj format groups, which
    have no such checkpoints) reject the mismatch."""
    scales = layer.weight_scale_2.float()
    spread = ((weight_global_scale - scales.min()) / weight_global_scale).item()
    if not spread > NVFP4_GLOBAL_SCALE_RTOL:
        return
    name = getattr(layer, "prefix", "") or type(layer).__name__
    message = (
        f"NVFP4 layer {name!r} fuses shards whose global weight scales "
        f"(weight_scale_2) differ by up to {spread:.2%}. The fused GEMM uses their "
        "max, which scales up the weights of the other shards. Export the shards "
        "of a fused layer with a shared amax."
    )
    if getattr(layer, "requires_shared_weight_global_scale", False):
        raise ValueError(message)
    # warning_once dedupes by text, so keep the per-layer details at debug level.
    logger.warning_once(
        "NVFP4 fused layers have shards with different global weight scales "
        "(weight_scale_2). The fused GEMM uses their max, which scales up the "
        "weights of the other shards. Export the shards of a fused layer with a "
        "shared amax."
    )
    logger.debug(message)


class KNvfp4Static(QuantKeyScheme):
    """NVFP4 weight scheme (W4A4 and W4A16 share it). Weight-role only today."""

    key = kNvfp4Static

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not WEIGHT:
            self.reject(role)
        if shapes.input_size_per_partition % 16 != 0:
            raise ValueError(
                "Unsupported model when in features size is not multiple of 16"
            )
        # Packed NVFP4 weight: 2 fp4 items per byte along the input dim.
        self.register_params(
            layer,
            "weight",
            (shapes.output_size_per_partition, shapes.input_size_per_partition // 2),
            torch.uint8,
            ModelWeightParameter,
            wl,
            input_dim=1,
            output_dim=0,
        )
        # Per-tensor global weight scale. Dummy loads use one positive value, as
        # a real fused checkpoint does, so the shared-scale check below passes.
        self.register_params(
            layer,
            "weight_scale_2",
            (shapes.num_partitions,),
            torch.float32,
            PerTensorScaleParameter,
            wl,
        )
        set_weight_attrs(layer.weight_scale_2, {"dummy_weight_value": 1e-3})
        # Per-block (group_size) weight scale. Initialized to NaN (rather than
        # left as torch.empty garbage) so an unloaded scale is unambiguously
        # detectable in process() below, matching the sentinel pattern in #45320.
        self.register_params(
            layer,
            "weight_scale",
            (
                shapes.output_size_per_partition,
                shapes.input_size_per_partition // ctx.group_size,
            ),
            torch.float8_e4m3fn,
            ModelWeightParameter,
            wl,
            input_dim=1,
            output_dim=0,
            init=float("nan"),
        )

    def process(self, layer, role) -> None:
        if role is not WEIGHT:
            self.reject(role)
        # Sanity-check: weight_scale must have been overwritten by the weight
        # loader. A value still equal to the NaN sentinel it was created with
        # means the FP4 weights were never actually loaded (e.g. the
        # checkpoint stores this layer as BF16 and the weight loader silently
        # skipped it).
        if torch.isnan(layer.weight_scale.float()).any():
            raise RuntimeError(
                f"NVFP4 weight_scale for layer "
                f"{getattr(layer, 'name', repr(layer))!r} was never loaded "
                "(still NaN). The checkpoint likely stores this layer as "
                "BF16 (not FP4). Fix: pass quant_config=None when "
                "constructing this layer, or add it to the quantization "
                "ignore list."
            )
        # Raw max, no reciprocation — Marlin/cutlass want ModelOpt's amax/2688.
        weight_global_scale = layer.weight_scale_2.max().to(torch.float32)
        check_shared_nvfp4_weight_global_scale(layer, weight_global_scale)
        replace_parameter(layer, "weight_global_scale", weight_global_scale)
        # Kernels read weight_global_scale; the loaded param keeps its data.
        retire_parameter(layer, "weight_scale_2")


class KNvfp4Dynamic(QuantKeyScheme):
    """NVFP4 activation scheme (W4A4). Has a static global input scale on disk;
    the per-group scale is computed at runtime inside the kernel."""

    key = kNvfp4Dynamic

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not ACT:
            self.reject(role)
        self.register_params(
            layer,
            "input_scale",
            (shapes.num_partitions,),
            torch.float32,
            PerTensorScaleParameter,
            wl,
        )

    def process(self, layer, role) -> None:
        if role is not ACT:
            self.reject(role)
        if torch.unique(layer.input_scale).numel() != 1:
            logger.warning_once(
                "In NVFP4 linear, the global input scale differs across "
                "parallel layers (e.g. q_proj, k_proj, v_proj). This will "
                "likely reduce accuracy. Consider a checkpoint with the same "
                "global NVFP4 scale for fused weights."
            )
        input_global_scale = layer.input_scale.max().to(torch.float32)
        replace_parameter(layer, "input_global_scale", input_global_scale)
        replace_parameter(
            layer,
            "input_global_scale_inv",
            (1.0 / layer.input_global_scale).to(torch.float32),
        )
        # Kernels read input_global_scale; the loaded param keeps its data.
        retire_parameter(layer, "input_scale")


class KFp8StaticTensor(QuantKeyScheme):
    """Plain per-tensor static FP8 — bivalent: serves BOTH the weight slot and
    the activation slot (W8A8). One key in both QuantSpec slots."""

    key = kFp8StaticTensorSym

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is WEIGHT:
            self.register_params(
                layer,
                "weight",
                (shapes.output_size_per_partition, shapes.input_size_per_partition),
                torch.float8_e4m3fn,
                ModelWeightParameter,
                wl,
                input_dim=1,
                output_dim=0,
            )
            layer.orig_dtype = shapes.params_dtype
            self.register_params(
                layer,
                "weight_scale",
                (shapes.num_partitions,),
                torch.float32,
                PerTensorScaleParameter,
                wl,
                init=FP8_SCALE_SENTINEL,
            )
        elif role is ACT:
            self.register_params(
                layer,
                "input_scale",
                (shapes.num_partitions,),
                torch.float32,
                PerTensorScaleParameter,
                wl,
                init=FP8_SCALE_SENTINEL,
            )
        else:
            self.reject(role)

    def process(self, layer, role) -> None:
        if role is WEIGHT:
            weight = layer.weight
            weight_scale = layer.weight_scale
            if current_platform.is_fp8_fnuz() and weight.dtype == torch.float8_e4m3fn:
                weight, weight_scale, input_scale = normalize_e4m3fn_to_e4m3fnuz(
                    weight, weight_scale, getattr(layer, "input_scale", None)
                )
                if input_scale is not None:
                    replace_parameter(layer, "input_scale", input_scale)
            max_w_scale = weight_scale.max()
            if not (weight_scale == weight_scale[0]).all():
                max_w_scale, weight = requantize_with_max_scale(
                    weight, weight_scale, layer.logical_widths
                )
            # Transposed here rather than in the kernel: ModelOpt maps each
            # fp8 key to exactly one kernel, so the layout is key-determined.
            replace_parameter(layer, "weight", weight.t())
            # The param keeps its checkpoint dims; Humming reads the (K, N) layout.
            layer.processed_weight_dims = (0, 1)
            replace_parameter(layer, "weight_scale", max_w_scale)
        elif role is ACT:
            if torch.unique(layer.input_scale).numel() != 1:
                logger.warning_once(
                    "In FP8 linear, the static input scale differs across "
                    "parallel layers (e.g. q_proj, k_proj, v_proj). Collapsing "
                    "them to the max will likely reduce accuracy. Consider a "
                    "checkpoint with the same input scale for fused weights."
                )
            replace_parameter(layer, "input_scale", layer.input_scale.max())
        else:
            self.reject(role)


class KFp8StaticChannel(QuantKeyScheme):
    """Per-channel static FP8 weight (the 'PcPt' weight). Weight-role only —
    there is no static per-channel *activation* today."""

    key = kFp8StaticChannelSym

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not WEIGHT:
            self.reject(role)
        self.register_params(
            layer,
            "weight",
            (shapes.output_size_per_partition, shapes.input_size_per_partition),
            torch.float8_e4m3fn,
            ModelWeightParameter,
            wl,
            input_dim=1,
            output_dim=0,
        )
        self.register_params(
            layer,
            "weight_scale",
            (shapes.output_size_per_partition,),
            torch.float32,
            ChannelQuantScaleParameter,
            wl,
            output_dim=0,
            init=FP8_SCALE_SENTINEL,
        )

    def process(self, layer, role) -> None:
        if role is not WEIGHT:
            self.reject(role)
        weight, weight_scale, _ = process_fp8_weight_channel_strategy(
            layer.weight, layer.weight_scale.data
        )
        replace_parameter(layer, "weight", weight)
        # The param keeps its checkpoint dims; Humming reads the (K, N) layout.
        layer.processed_weight_dims = (0, 1)
        replace_parameter(layer, "weight_scale", weight_scale)


class KFp8Block128(QuantKeyScheme):
    """128x128 block-static FP8 weight ('PbWo'). Weight-role only. ModelOpt
    exports the scale 4-D [out_blk,1,in_blk,1]; process squeezes to 2-D.
    No transpose (block kernel keeps [out,in])."""

    key = kFp8Static128BlockSym

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not WEIGHT:
            self.reject(role)
        out = shapes.output_size_per_partition
        in_ = shapes.input_size_per_partition
        # Scale sized by cdiv to match the checkpoint's block grid (the last
        # output block may be partial). Weight is registered at its logical
        # size; a non-128 output width is padded to a block boundary by the
        # _Fp8PbWoPartialBlock format scheme. Input must be 128-aligned (same as
        # #53132, which only pads the output).
        if in_ % 128 != 0:
            raise ValueError(f"FP8_PB_WO requires in divisible by 128, got {in_}")
        self.register_params(
            layer,
            "weight",
            (out, in_),
            torch.float8_e4m3fn,
            ModelWeightParameter,
            wl,
            input_dim=1,
            output_dim=0,
        )
        ob, ib = cdiv(out, 128), in_ // 128
        self.register_params(
            layer,
            "weight_scale",
            (ob, 1, ib, 1),
            torch.float32,
            BlockQuantScaleParameter,
            wl,
            input_dim=2,
            output_dim=0,
            init=FP8_SCALE_SENTINEL,
        )
        layer.weight_block_size = [128, 128]

    def process(self, layer, role) -> None:
        if role is not WEIGHT:
            self.reject(role)
        s = layer.weight_scale.data
        if s.dim() == 4:
            s = s.squeeze(1).squeeze(-1)  # [ob,1,ib,1] -> [ob,ib]
        elif s.dim() != 2:
            raise ValueError(
                f"Unexpected FP8_PB_WO weight_scale shape {tuple(s.shape)}"
            )
        replace_parameter(layer, "weight_scale", s.contiguous())


class KMxfp8Static(QuantKeyScheme):
    """MXFP8 weight: fp8-e4m3 values + per-32-block e8m0 (uint8) scale.
    Weight-role only. process is validate-only plus an idempotency guard."""

    key = kMxfp8Static

    @staticmethod
    def get_scale_weight_loader(weight_loader: Callable, ctx: CkptCtx) -> Callable:
        block_rows, block_cols = ctx.scale_block_size or (1, MXFP8_BLOCK_SIZE)
        if block_rows < 1 or block_cols != MXFP8_BLOCK_SIZE:
            raise NotImplementedError(
                f"MXFP8 checkpoint scale block {ctx.scale_block_size} is unsupported"
            )

        def scaled_loader(param, loaded_weight, *args, **kwargs):
            assert loaded_weight.dtype in (torch.uint8, torch.float8_e8m0fnu)
            loaded_weight = loaded_weight.view(torch.uint8).repeat_interleave(
                block_rows, dim=0
            )
            return weight_loader(param, loaded_weight, *args, **kwargs)

        return scaled_loader if block_rows > 1 else weight_loader

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not WEIGHT:
            self.reject(role)
        if shapes.input_size_per_partition % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(
                f"MXFP8 requires input size divisible by {MXFP8_BLOCK_SIZE}, "
                f"got {shapes.input_size_per_partition}"
            )
        self.register_params(
            layer,
            "weight",
            (shapes.output_size_per_partition, shapes.input_size_per_partition),
            MXFP8_VALUE_DTYPE,
            ModelWeightParameter,
            wl,
            input_dim=1,
            output_dim=0,
        )
        scale_loader = self.get_scale_weight_loader(wl, ctx)
        self.register_params(
            layer,
            "weight_scale",
            (
                shapes.output_size_per_partition,
                shapes.input_size_per_partition // MXFP8_BLOCK_SIZE,
            ),
            MXFP8_SCALE_DTYPE,
            ModelWeightParameter,
            scale_loader,
            input_dim=1,
            output_dim=0,
        )
        layer.weight_block_size = [1, MXFP8_BLOCK_SIZE]

    def process(self, layer, role) -> None:
        if role is not WEIGHT:
            self.reject(role)
        # Idempotency: the emulation kernel's post-load may replace the 1-byte
        # MXFP8 weight with BF16 (VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD, default
        # on). On a weight reload process runs again after that swap, so skip
        # the fp8 asserts when the weight is already >=2-byte.
        if layer.weight.element_size() >= 2:
            return
        if getattr(layer, "is_bmm", False) and layer.weight.ndim == 3:
            return
        assert layer.weight.ndim == 2 and layer.weight.dtype == MXFP8_VALUE_DTYPE
        assert layer.weight_scale.ndim == 2
        assert layer.weight_scale.dtype == MXFP8_SCALE_DTYPE


class KInt8Static(QuantKeyScheme):
    """Symmetric int8 weight with a scale per `ctx.group_size` input elements
    (INT8_PB_WO). Weight-role only.

    The checkpoint stores int8 `[out, in]`; the loader repacks it into the
    WNA16 kernels' layout: uint8b128 (`q + 128`), four per int32 along the
    input dim.
    """

    key = kInt8Static

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not WEIGHT:
            self.reject(role)
        out, in_ = shapes.output_size_per_partition, shapes.input_size_per_partition
        group_size = ctx.group_size
        if in_ % 4 or in_ % group_size:
            raise ValueError(
                f"INT8_PB_WO requires input size per partition ({in_}) divisible "
                f"by 4 and by group_size ({group_size})"
            )

        def weight_loader(param, loaded_weight, *args, **kwargs):
            return wl(param, _pack_int8_pb_wo(loaded_weight), *args, **kwargs)

        self.register_params(
            layer,
            "weight",
            (out, in_ // 4),
            torch.int32,
            PackedvLLMParameter,
            weight_loader,
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=4,
        )
        # NaN until loaded, so a missing scale fails in process().
        self.register_params(
            layer,
            "weight_scale",
            (out, in_ // group_size),
            shapes.params_dtype,
            GroupQuantScaleParameter,
            wl,
            input_dim=1,
            output_dim=0,
            init=float("nan"),
        )

    def process(self, layer, role) -> None:
        if role is not WEIGHT:
            self.reject(role)
        if torch.isnan(layer.weight_scale).any():
            raise RuntimeError(
                f"INT8_PB_WO weight_scale of {getattr(layer, 'prefix', layer)!r} "
                "was never loaded; the checkpoint does not store this layer as "
                "INT8_PB_WO."
            )


class KDynamicNoParam(QuantKeyScheme):
    """Dynamic activation with no stored scale (W8A8): quantized at runtime in
    the kernel. NOT the same as activation=None (weight-only) — init_fp8 needs a
    non-None activation key. Activation-role only. Serves the fp8 per-token, fp8
    per-block, and mxfp8 dynamic activation keys."""

    def create_weights(self, layer, role, ctx, shapes, wl) -> None:
        if role is not ACT:
            self.reject(role)
        # dynamic -> nothing stored

    def process(self, layer, role) -> None:
        if role is not ACT:
            self.reject(role)


SCHEME_FOR: dict[QuantKey | None, QuantKeyScheme] = {
    kNvfp4Static: KNvfp4Static(),
    kNvfp4Dynamic: KNvfp4Dynamic(),
    kFp8StaticTensorSym: KFp8StaticTensor(),
    kFp8StaticChannelSym: KFp8StaticChannel(),
    kFp8Static128BlockSym: KFp8Block128(),
    kMxfp8Static: KMxfp8Static(),
    kInt8Static: KInt8Static(),
    kFp8DynamicTokenSym: KDynamicNoParam(),
    kFp8Dynamic128Sym: KDynamicNoParam(),
    kMxfp8Dynamic: KDynamicNoParam(),
}


def maybe_fuse_global_scales(layer) -> None:
    """Alpha = input_global_scale * weight_global_scale, presence-gated.

    W4A4 has both -> computed; W4A16 has no input_global_scale -> skipped.
    """
    if hasattr(layer, "weight_global_scale") and hasattr(layer, "input_global_scale"):
        replace_parameter(
            layer, "alpha", layer.input_global_scale * layer.weight_global_scale
        )


def select_linear_kernel(
    spec: QuantSpec,
    layer,
    rt: RuntimeDtypes,
    weight_shape: tuple[int, int] | None = None,
    ctx: CkptCtx | None = None,
):
    """Thin family dispatcher on the weight key: nvfp4 / mxfp8 / int8 / fp8."""
    w = spec.weight
    assert isinstance(w, QuantKey), f"resolve() must supply a weight key, got {w!r}"
    if w == kInt8Static:
        assert ctx is not None and ctx.group_size, "INT8_PB_WO needs a group_size"
        config = MPLinearLayerConfig(
            full_weight_shape=(layer.input_size, layer.output_size),
            partition_weight_shape=(
                layer.input_size_per_partition,
                layer.output_size_per_partition,
            ),
            weight_type=w.dtype,
            act_type=rt.input_dtype,
            group_size=ctx.group_size,
            zero_points=False,
        )
        return choose_mp_linear_kernel(config)(
            config, w_q_param_name="weight", w_s_param_name="weight_scale"
        )
    if w.dtype == FP4_DTYPE:
        # W4A16 (activation is None) → use_a16=True, auto prefers FlashInfer
        # CuTe-DSL backend on SM100/103 when available and Marlin otherwise,
        # and honors --linear-backend (#50273); W4A4 → use_a16=False.
        return init_nvfp4_linear_kernel(use_a16=spec.activation is None)
    if w.scale.dtype == MXFP8_SCALE_DTYPE:
        return init_mxfp8_linear_kernel(
            weight_shape=weight_shape or layer.weight.shape,
            bmm_batch_size=getattr(layer, "bmm_batch_size", None),
            activation_quant_key=spec.activation,
        )
    # fp8 family: init_fp8 routes block-vs-plain itself off the activation key,
    # and needs a real key -- weight-only fp8 is not a ModelOpt format.
    act = spec.activation
    assert isinstance(act, QuantKey), f"fp8 needs an activation key, got {act!r}"
    return init_fp8_linear_kernel(
        activation_quant_key=act,
        weight_quant_key=w,
        input_dtype=rt.input_dtype,
        out_dtype=rt.out_dtype,
        weight_shape=weight_shape or layer.weight.shape,
        module_name=type(layer).__name__,
    )


class FormatScheme:
    """Optional per-format hooks that compose *around* the QuantKey schemes.

    Extension seam for residue that belongs to a format as a whole rather than a
    single QuantKey — an extra parameter the weight/activation schemes don't
    cover, or a tweak before/after their `process`. All hooks default to
    no-ops; most formats need none (they are a pure `(weight, activation)` key
    pair). To add one: subclass, override the hooks you need, and return an
    instance from the format's `resolve()` branch — no change to
    `ModelOptLinearMethod` itself.
    """

    def extra_weights(self, layer, shapes: "Shapes", ctx: CkptCtx, wl) -> None:
        """Register format-level params (after the key schemes' weights)."""

    def kernel_weight_shape(self, layer) -> tuple[int, int]:
        """Return the weight shape the selected kernel will receive."""
        return tuple(layer.weight.shape)

    def pre_process(self, layer) -> None:
        """Run before the key schemes' `process`."""

    def post_process(self, layer) -> None:
        """Run after the key schemes' `process`, before the kernel's."""

    def apply(self, layer, x, bias, kernel_apply):
        """Wrap the kernel's forward. `kernel_apply(layer, x, bias) -> Tensor`.

        Default: delegate unchanged. A format whose residue lives at compute
        time (e.g. run the GEMM on a padded weight then slice the output back
        to its logical width, #53132-style) overrides this and calls
        `kernel_apply` in the middle.
        """
        return kernel_apply(layer, x, bias)


class _Fp8PbWoPartialBlock(FormatScheme):
    """FP8_PB_WO output width that is not a multiple of 128 (a partial trailing
    block; e.g. GLM's replicated `fused_qkv_a_proj` = 2048 + 576 = 2624).

    The block kernel needs full 128-blocks, so pad the weight up to the block
    boundary with zeros before the kernel's post-load, then slice the GEMM
    output back to the logical width. This is #53132's approach, expressed as
    the format's compute-time residue on the generic method. The cdiv-sized
    scale from `KFp8Block128` already matches the padded block count, so only
    the weight rows and the output need adjusting.
    """

    def kernel_weight_shape(self, layer) -> tuple[int, int]:
        out, in_ = layer.weight.shape
        return (cdiv(out, 128) * 128, in_)

    def post_process(self, layer) -> None:
        w = layer.weight
        out = w.shape[0]
        pad = (-out) % 128
        if not pad:
            return
        layer._pbwo_logical_out = out
        padded = w.data.new_zeros(out + pad, w.shape[1])
        padded[:out].copy_(w.data)
        replace_parameter(layer, "weight", padded)

    def apply(self, layer, x, bias, kernel_apply):
        logical = getattr(layer, "_pbwo_logical_out", None)
        if logical is None:  # width was block-aligned: nothing to trim
            return kernel_apply(layer, x, bias)
        # Run the GEMM on the padded weight without bias, then trim to the
        # logical width and add bias (the padded rows produce zeros we drop).
        out = kernel_apply(layer, x, None)
        out = out[..., :logical].contiguous()
        return out if bias is None else out.add_(bias)


_PB_WO_PARTIAL_BLOCK = _Fp8PbWoPartialBlock()


class _DropInputScale(FormatScheme):
    """Interim: register then drop a W4A16 checkpoint's on-disk input_scale.

    Kept for backward compat with previously-exported ModelOpt checkpoints.
    """

    def extra_weights(self, layer, shapes, ctx, wl) -> None:
        data = torch.full((shapes.num_partitions,), torch.nan)
        layer.register_parameter(
            "input_scale", PerTensorScaleParameter(data=data, weight_loader=wl)
        )

    def post_process(self, layer) -> None:
        scale = getattr(layer, "input_scale", None)
        if scale is None:
            return
        if not torch.isnan(scale).all():
            logger.warning_once(
                "Dropping input_scale from a weight-only W4A16 NVFP4 "
                "checkpoint (deprecated)."
            )
        # Weight-only: no kernel reads it; the loaded param keeps its data.
        retire_parameter(layer, "input_scale")


_DROP_INPUT_SCALE = _DropInputScale()


@register_weight_loader_v2_supported_method
class ModelOptLinearMethod(LinearMethodBase):
    """Generic, format-agnostic ModelOpt linear method. Holds a weight scheme +
    an activation scheme (from the QuantSpec pair) and an optional
    `FormatScheme`, runs a fixed lifecycle, selects the kernel from the pair,
    and applies.

    Registered for weight_loader_v2 (like every ModelOpt linear method) so the
    `BasevLLMParameter` params route through the v2 fused loader, not the
    legacy shape-assert path.
    """

    def __init__(
        self,
        spec: QuantSpec,
        ctx: CkptCtx,
        format_scheme=None,
    ) -> None:
        self.spec = spec
        self.ctx = ctx
        self.fmt = format_scheme or FormatScheme()
        self.wkey = SCHEME_FOR[spec.weight]
        self.akey = None if spec.activation is None else SCHEME_FOR[spec.activation]
        # Only the fp8/mxfp8 kernels read input_dtype; nvfp4 ignores it. During
        # real serving model_config is always set; fall back defensively when
        # there is no config context (bare unit-test dispatch).
        model_config = getattr(get_current_vllm_config_or_none(), "model_config", None)
        dtype = (
            model_config.dtype
            if model_config is not None
            else torch.get_default_dtype()
        )
        self.out_dtype = dtype
        self.input_dtype = dtype
        self.kernel: Any = None

    @property
    def supports_pre_processed_weights(self) -> bool:  # type: ignore[override]
        w = self.spec.weight
        return isinstance(w, QuantKey) and (
            w.dtype == FP4_DTYPE
            or (
                w in (kFp8StaticTensorSym, kFp8StaticChannelSym)
                and isinstance(self.kernel, CutlassFp8LinearKernel)
                and type(self.fmt) is FormatScheme
            )
            or (
                w == kFp8Static128BlockSym
                and isinstance(self.kernel, CutlassFp8BlockLinearKernel)
                and type(self.fmt) is _Fp8PbWoPartialBlock
            )
            or (
                w == kMxfp8Static
                and self.kernel is not None
                and self.kernel.supports_pre_processed_weights
            )
            or (
                w == kInt8Static
                and isinstance(self.kernel, MarlinLinearKernel)
                and self.kernel.config.act_type in (torch.float16, torch.bfloat16)
            )
        )

    def create_weights(
        self,
        layer,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = sum(output_partition_sizes)
        shapes = Shapes(output_partition_sizes, input_size_per_partition, params_dtype)

        self.wkey.create_weights(layer, WEIGHT, self.ctx, shapes, weight_loader)
        if self.akey:
            self.akey.create_weights(layer, ACT, self.ctx, shapes, weight_loader)
        self.fmt.extra_weights(layer, shapes, self.ctx, weight_loader)

        rt = RuntimeDtypes(self.input_dtype, self.out_dtype)
        self.kernel = select_linear_kernel(
            self.spec,
            layer,
            rt,
            weight_shape=self.fmt.kernel_weight_shape(layer),
            ctx=self.ctx,
        )
        if self.spec.weight == kInt8Static and isinstance(
            self.kernel, MarlinLinearKernel
        ):
            # Marlin reads an empty zero-point parameter for symmetric INT8.
            # Register it before processed tensors are attached so the daemon's
            # runtime handle has a destination in the meta model as well.
            layer.register_parameter("w_zp", marlin_make_empty(layer.weight.device))
        expose_input_quant_key(layer, self.kernel)

    def process_weights_after_loading(self, layer) -> None:
        if self.spec.weight == kMxfp8Static and getattr(layer, "is_bmm", False):
            self.kernel = init_mxfp8_linear_kernel(
                weight_shape=(layer.weight.shape[-2], layer.weight.shape[-1]),
                bmm_batch_size=layer.bmm_batch_size,
                activation_quant_key=self.spec.activation,
            )
        if is_weights_pre_processed():
            if not self.supports_pre_processed_weights:
                raise RuntimeError(
                    f"{type(self.kernel).__name__} cannot use pre-processed weights"
                )
            if self.spec.weight in (kFp8StaticTensorSym, kFp8StaticChannelSym):
                layer.processed_weight_dims = (0, 1)
            elif self.spec.weight == kFp8Static128BlockSym:
                logical_out = layer.output_size_per_partition
                if logical_out % 128:
                    layer._pbwo_logical_out = logical_out
            elif self.spec.weight == kInt8Static:
                # Marlin requires an empty zero-point parameter for symmetric
                # weight-only quantization. The daemon already exported the
                # repacked weight and scale, so only select this handle.
                assert isinstance(self.kernel, MarlinLinearKernel)
                self.kernel.w_zp_name = "w_zp"
            return
        self.fmt.pre_process(layer)
        self.wkey.process(layer, WEIGHT)
        if self.akey:
            self.akey.process(layer, ACT)
        maybe_fuse_global_scales(layer)
        self.fmt.post_process(layer)
        layer.is_w4a16_nvfp4 = (
            self.spec.weight == kNvfp4Static and self.spec.activation is None
        )
        if getattr(layer, "_retain_weight_for_gather", False):
            if not layer.is_w4a16_nvfp4:
                raise NotImplementedError(
                    "Gathered projection is only supported for ModelOpt W4A16 "
                    "NVFP4 weights."
                )
            assert self.ctx.group_size is not None
            # Copies: the kernel may write its layout into the params in place.
            for name, src in (
                ("_nvfp4_weight_for_gather", layer.weight),
                ("_nvfp4_weight_scale_for_gather", layer.weight_scale),
                ("_nvfp4_weight_global_scale_for_gather", layer.weight_global_scale),
            ):
                refill_derived(layer, name, src.detach().clone())
            layer._nvfp4_group_size_for_gather = self.ctx.group_size
        self.kernel.process_weights_after_loading(layer)

    def dequantize_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        """Reconstruct serialized weights for online requantization."""
        if self.wkey.key is kMxfp8Static:
            return dequant_mxfp8_to_bf16(
                layer.weight.contiguous(), layer.weight_scale.contiguous()
            )
        if self.wkey.key is kNvfp4Static:
            assert self.ctx.group_size is not None, "NVFP4 requires a group_size"
            return dequantize_nvfp4_linear_weight(
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                layer.logical_widths,
                self.out_dtype,
                self.ctx.group_size,
                invert_global_scales=False,
            )
        raise NotImplementedError(
            "ModelOpt weight dequantization is only supported for MXFP8 and NVFP4."
        )

    def apply(self, layer, x, bias=None):
        return self.fmt.apply(
            layer,
            x,
            bias,
            lambda lyr, inp, b: self.kernel.apply_weights(layer=lyr, x=inp, bias=b),
        )


def resolve(algo: str, subcfg, prefix: str):
    """Turn a sub-config into (QuantSpec, CkptCtx, format_scheme).

    Strictly read-only over `subcfg`: in mixed precision the same sub-config
    is shared with the MoE method, so writing back would leak a linear-only
    change into MoE.
    """
    if algo == "FP8":
        # Plain per-tensor static FP8 (W8A8): same key in both slots (bivalent).
        ctx = CkptCtx()
        return (
            QuantSpec(weight=kFp8StaticTensorSym, activation=kFp8StaticTensorSym),
            ctx,
            None,
        )
    if algo == "FP8_PER_CHANNEL_PER_TOKEN":
        # PcPt: per-channel static weight, dynamic per-token activation (W8A8).
        ctx = CkptCtx()
        return (
            QuantSpec(weight=kFp8StaticChannelSym, activation=kFp8DynamicTokenSym),
            ctx,
            None,
        )
    if algo == "FP8_PB_WO":
        # PbWo: 128x128 block-static weight, dynamic per-block activation (W8A8).
        # The block kernel's post-load runs here; CompressedTensors block-FP8
        # is the reference for this path. The FormatScheme pads a non-128 output
        # width to a block boundary and trims the output back (#53132) -- a no-op
        # for the common block-aligned case.
        ctx = CkptCtx()
        return (
            QuantSpec(weight=kFp8Static128BlockSym, activation=kFp8Dynamic128Sym),
            ctx,
            _PB_WO_PARTIAL_BLOCK,
        )
    if algo == "MXFP8":
        # MXFP8: block(32) e4m3 weight + e8m0 scale, dynamic activation.
        ctx = CkptCtx()
        return QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic), ctx, None
    if algo == "INT8_PB_WO":
        # Per-block int8 weight, no activation quant (-> WNA16 kernels).
        group_size = subcfg.layer_group_size(prefix)
        if not group_size:
            raise ValueError(f"ModelOpt INT8_PB_WO requires a group_size ({prefix!r}).")
        ctx = CkptCtx(group_size=group_size)
        return QuantSpec(weight=kInt8Static, activation=None), ctx, None

    # NVFP4 family (W4A4 / W4A16).
    ctx = CkptCtx(group_size=subcfg.group_size)
    if algo == "NVFP4":
        # W4A4: static fp4 weight + dynamic fp4 activation (has a static global
        # input scale). alpha = weight_gs * input_gs.
        return QuantSpec(weight=kNvfp4Static, activation=kNvfp4Dynamic), ctx, None
    if algo == "W4A16_NVFP4":
        # W4A16: fp4 weight, no activation quant (-> Marlin). _DROP_INPUT_SCALE
        # is a no-op for genuine exports; keeps legacy input_scale ckpts loading.
        return QuantSpec(weight=kNvfp4Static, activation=None), ctx, _DROP_INPUT_SCALE
    raise NotImplementedError(f"resolve: unsupported ModelOpt linear algo {algo!r}")


# Bespoke-method escape hatch. Almost every ModelOpt linear format is a
# (weight, activation) QuantKey pair handled by the generic ModelOptLinearMethod
# (optionally + a FormatScheme), so this stays empty. A format that genuinely
# cannot be expressed that way — a fundamentally different create/process/apply
# lifecycle — registers its own LinearMethodBase here, keyed by algo:
#
#     LINEAR_METHOD_BUILDERS["FOO"] = lambda cfg, prefix: ModelOptFooLinearMethod(cfg)
#
# Keep the ModelOpt* class-name prefix and decorate the class with
# @register_weight_loader_v2_supported_method if it uses BasevLLMParameter
# params. Also add the algo to the owning config's quant_method validation.
LINEAR_METHOD_BUILDERS: dict[str, Callable[..., LinearMethodBase]] = {}


def build_linear_method(config, algo: str, prefix: str) -> LinearMethodBase:
    """Construct the linear method for `algo`.

    Returns a bespoke method if one is registered in `LINEAR_METHOD_BUILDERS`,
    else the generic `ModelOptLinearMethod` built from `resolve(algo, config,
    prefix)`. Single indirection point shared by the homogeneous and
    mixed-precision dispatch, so a new format plugs in without editing either
    `get_quant_method`.
    """
    builder = LINEAR_METHOD_BUILDERS.get(algo)
    if builder is not None:
        return builder(config, prefix)
    spec, ctx, format_scheme = resolve(algo, config, prefix)
    return ModelOptLinearMethod(spec, ctx, format_scheme)
