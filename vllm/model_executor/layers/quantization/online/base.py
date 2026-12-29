# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import torch

import vllm.envs as envs
from vllm.config.quantization import (
    _ONLINE_SHORTHANDS,
    QuantizationConfigArgs,
    QuantSpec,
    layer_target_spec_scope,
)
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    should_ignore_layer,
)
from vllm.model_executor.layers.quantization.input_hadamard import (
    InputHadamardLinearMethod,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerBlockOnlineLinearMethod,
    Fp8PerBlockOnlineMoEMethod,
    Fp8PerTensorOnlineLinearMethod,
    Fp8PerTensorOnlineMoEMethod,
    Fp8PtpcOnlineLinearMethod,
    Fp8PtpcOnlineMoEMethod,
    OnlineLinearBase,
)
from vllm.model_executor.layers.quantization.online.int4 import (
    Int4PerGroup32AsymLMHeadMethod,
    Int4PerGroup32OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.online.int8 import (
    Int8OnlineMoEMethod,
    Int8PerChannelLMHeadMethod,
    Int8PerGroup32LMHeadMethod,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    OnlineLMHeadMethodBase,
)
from vllm.model_executor.layers.quantization.online.loading import (
    checkpoint_method,
)
from vllm.model_executor.layers.quantization.online.lut_b import (
    LutBOnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    Mxfp4OnlineLinearMethod,
    Mxfp4OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
    Mxfp8OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    Nvfp4OnlineMoEMethod,
    Nvfp4WeightOnlyOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.config_utils import (
    find_matching_patterns,
    get_layer_name_after_index,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import mxfp4_quantize
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static32,
    kInt4Static32Asym,
    kInt8Static32Sym,
    kInt8StaticChannelSym,
    kLutBStatic,
    kMxfp4Static,
    kMxfp8Static,
    kNvfp4Static,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead


class OnlineQuantizationSource(StrEnum):
    """Supported online quantization configuration sources."""

    linear = "linear"  # LinearBase
    moe = "moe"  # RoutedExperts
    lm_head = "lm_head"  # ParallelLMHead
    targets = "targets"


# Online dispatch tables, keyed by the QuantSpec.weight QuantKey.
_ONLINE_LINEAR_METHODS: dict[QuantKey, type] = {
    kFp8StaticTensorSym: Fp8PerTensorOnlineLinearMethod,
    kFp8Static128BlockSym: Fp8PerBlockOnlineLinearMethod,
    kFp8StaticChannelSym: Fp8PtpcOnlineLinearMethod,
    kMxfp8Static: Mxfp8OnlineLinearMethod,
    kMxfp4Static: Mxfp4OnlineLinearMethod,
    kNvfp4Static: Nvfp4WeightOnlyOnlineLinearMethod,
    # lm_head only (`OnlineLMHeadMethodBase`).
    kInt4Static32Asym: Int4PerGroup32AsymLMHeadMethod,
    kInt8StaticChannelSym: Int8PerChannelLMHeadMethod,
    kInt8Static32Sym: Int8PerGroup32LMHeadMethod,
}

# Online linear methods validated with `QuantSpec.hadamard_size`.
_ONLINE_HADAMARD_LINEAR_METHODS: frozenset[type] = frozenset({Mxfp4OnlineLinearMethod})

_ONLINE_MOE_METHODS: dict[QuantKey, type] = {
    kFp8StaticTensorSym: Fp8PerTensorOnlineMoEMethod,
    kFp8Static128BlockSym: Fp8PerBlockOnlineMoEMethod,
    kFp8StaticChannelSym: Fp8PtpcOnlineMoEMethod,
    kMxfp8Static: Mxfp8OnlineMoEMethod,
    kMxfp4Static: Mxfp4OnlineMoEMethod,
    kInt8StaticChannelSym: Int8OnlineMoEMethod,
    kInt4Static32: Int4PerGroup32OnlineMoEMethod,
    kNvfp4Static: Nvfp4OnlineMoEMethod,
    kLutBStatic: LutBOnlineMoEMethod,
}

# Quantizers for full-precision fused shared-expert weights, keyed by the routed
# experts' weight QuantKey. Each shard is quantized to the checkpoint layout on
# arrival, so only block-local schemes are supported.
ONLINE_SHARED_EXPERT_QUANTIZERS: dict[
    QuantKey, Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
] = {
    kMxfp4Static: mxfp4_quantize,
}

# Dequantizers `(weight, weight_scale) -> high precision weight` of quantized fused
# shared-expert checkpoint weights, keyed by the checkpoint weight QuantKey.
ONLINE_SHARED_EXPERT_DEQUANTIZERS: dict[
    QuantKey, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
] = {
    kMxfp8Static: dequant_mxfp8_to_bf16,
}


def _resolved_target(target: str | QuantSpec) -> tuple:
    """Comparable identity of a `quantization_config.targets` value.

    Returns one `(weight, activation, activation was explicit, hadamard_size)`
    tuple per layer kind (linear, MoE), or `None` for a kind the target does not
    define: a shorthand name and the equivalent `QuantSpec` therefore compare
    equal, while an omitted activation still differs from an explicit `null`.
    """
    if isinstance(target, str):
        shorthand = _ONLINE_SHORTHANDS[target]
        # A one-sided shorthand applies its spec to either layer kind, like the
        # equivalent `QuantSpec` does, so compare it that way.
        specs = (
            shorthand.linear or shorthand.moe,
            shorthand.moe or shorthand.linear,
        )
    else:
        specs = (target, target)
    return tuple(
        None
        if spec is None
        else (
            spec.weight,
            spec.activation,
            "activation" in spec.fields_set,
            spec.hadamard_size,
        )
        for spec in specs
    )


def _find_matching_targets(
    prefix: str,
    targets: Mapping[str, str | QuantSpec],
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
) -> list[str]:
    per_shard_matches = find_matching_patterns(
        prefix, targets, fused_mapping, use_fnmatch=True
    )
    if all(len(matches) == 0 for matches in per_shard_matches):
        return []
    if any(len(matches) == 0 for matches in per_shard_matches):
        raise ValueError(
            f"Found unmatched shards for {prefix}: {per_shard_matches}. vLLM "
            "requires all shards of a fused layer to match a target."
        )
    if any(len(matches) > 1 for matches in per_shard_matches):
        raise ValueError(
            f"Found multiple quantization_config.targets matches for the "
            f"shards of {prefix}: {per_shard_matches}. Each shard may match "
            "at most one target."
        )

    matched_patterns = [next(iter(matches)) for matches in per_shard_matches]
    target_values = [_resolved_target(targets[pattern]) for pattern in matched_patterns]
    if any(target != target_values[0] for target in target_values[1:]):
        raise ValueError(
            f"Found different quantization_config.targets values for the "
            f"shards of {prefix}: {matched_patterns}. vLLM requires all "
            "shards of a fused layer to use the same target."
        )
    return [matched_patterns[0]]


class OnlineQuantizationConfig(QuantizationConfig):
    """Model-level config for online quantization (quantize fp16/bf16 weights
    during model loading, without requiring a pre-quantized checkpoint)."""

    def __init__(
        self,
        args: QuantizationConfigArgs,
    ) -> None:
        super().__init__()
        if args.targets is None and all(
            spec is None for spec in (args.linear, args.moe, args.lm_head)
        ):
            raise ValueError(
                "OnlineQuantizationConfig requires at least one of "
                "quantization_config.linear, moe, lm_head or targets to be set."
            )
        self.args = args
        self.ignored_layers: list[str] = args.ignore
        self.quantized_layers: dict[str, tuple[str, str, str | None]] = {}
        # `targets` patterns that selected at least one layer. Unlike
        # `quantized_layers`, this also counts layers that keep their checkpoint
        # weights, e.g. under an activation-only target.
        self.matched_target_patterns: set[str] = set()
        self.online_quantization_time = 0.0

    def is_ignored_layer(self, prefix: str) -> bool:
        """Whether `quantization_config.ignore` leaves `prefix` unquantized."""
        return should_ignore_layer(
            prefix,
            ignore=self.ignored_layers,
            fused_mapping=self.packed_modules_mapping,
            use_fnmatch=True,
        )

    @classmethod
    def for_draft_lm_head(cls, spec: QuantSpec) -> "OnlineQuantizationConfig":
        """Build a fresh config for a draft head, independent of the verifier."""
        from vllm.platforms import current_platform

        if (
            spec.weight == kFp8StaticChannelSym
            and "activation" not in spec.fields_set
            and current_platform.is_cuda()
            and not current_platform.supports_fp8()
        ):
            spec = QuantSpec(
                weight=spec.weight, activation=None, hadamard_size=spec.hadamard_size
            )
        return cls(QuantizationConfigArgs(lm_head=spec))

    @property
    def unmatched_selections(self) -> list[str]:
        """`quantization_config.targets` patterns that selected no layer, in
        config order, or `lm_head` if that field quantized no layer. Only
        meaningful once every layer of the model is built."""
        if self.args.lm_head is not None and all(
            source != OnlineQuantizationSource.lm_head
            for source, _, _ in self.quantized_layers.values()
        ):
            return ["lm_head"]
        return [
            pattern
            for pattern in self.args.targets or ()
            if pattern not in self.matched_target_patterns
        ]

    @property
    def quantized_layer_summaries(self) -> list[str]:
        counts: dict[tuple[str, str, str | None, str], int] = {}
        for layer_name, (
            source,
            quant_key_str,
            target_pattern,
        ) in self.quantized_layers.items():
            key = (
                get_layer_name_after_index(layer_name),
                source,
                target_pattern,
                quant_key_str,
            )
            counts[key] = counts.get(key, 0) + 1

        summaries = []
        # Build summary entries as
        # `self_attn.o_proj: 24 (from targets: re:.*self_attn\.o_proj, mxfp4`
        for (layer_type, source, target_pattern, quant_key_str), count in sorted(
            counts.items()
        ):
            pattern_prefix = f"{target_pattern}, " if target_pattern else ""
            summaries.append(
                f"{layer_type}: {count} "
                f"(from {source}: {pattern_prefix}{quant_key_str})"
            )
        return summaries

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "online"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        # Note: as more online quant schemes will be added, this
        # value will become the minimum across all supported schemes.
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OnlineQuantizationConfig":
        raise NotImplementedError(
            "OnlineQuantizationConfig does not support loading from a "
            "checkpoint config. Use quantization_config or "
            "quantization='fp8_per_tensor'/'fp8_per_block' instead."
        )

    def _get_method_cls(
        self,
        spec: QuantSpec | None,
        table: dict[QuantKey, type],
        layer_cls: type[torch.nn.Module],
    ) -> type | None:
        """Resolve the online method class for a layer's quantization spec.

        Args:
            spec: Quantization specification to resolve.
            table: Mapping from weight quantization keys to method classes.
            layer_cls: Type of the layer that will use the resolved method.

        Returns:
            The matching method class, or None when `spec` has no weight
            quantization.

        """
        if spec is None or spec.weight is None:
            return None
        cls = table.get(spec.weight)
        if cls is None:
            raise ValueError(
                f"online quantization for {layer_cls.__name__} with "
                f"weight={spec.weight} is not supported; supported weight "
                f"keys: {sorted(str(k) for k in table)}"
            )
        if issubclass(cls, OnlineLMHeadMethodBase) and not issubclass(
            layer_cls, ParallelLMHead
        ):
            raise ValueError(
                f"weight={spec.weight} quantizes only the lm_head: set it in "
                "quantization_config.lm_head or a targets pattern naming the "
                f"lm_head, not for {layer_cls.__name__} layers."
            )
        # TODO: InputHadamardLinearMethod is format-agnostic; allow the
        # remaining linear methods and MoE once validated.
        if (
            spec.hadamard_size is not None
            and cls not in _ONLINE_HADAMARD_LINEAR_METHODS
        ):
            raise NotImplementedError(
                f"hadamard_size is not yet supported for online {cls.__name__}; "
                "supported: "
                f"{sorted(c.__name__ for c in _ONLINE_HADAMARD_LINEAR_METHODS)}"
            )
        return cls

    def resolve_quant_method_cls(
        self, layer_cls: type[torch.nn.Module], prefix: str
    ) -> tuple[OnlineQuantizationSource, str, str | None, QuantSpec, type] | None:
        """Resolve quantization metadata and method class without instantiating it.

        Args:
            layer_cls: Type of layer for which to resolve online quantization.
            prefix: Fully qualified layer name.

        Returns:
            A tuple of source, quantization key string, target pattern, spec
            with its resolved activation key, and method class. Returns None
            when online quantization does not apply to the layer. The returned
            spec's `fields_set` is not user input.

        """
        quant_spec: QuantSpec | None
        if self.args.targets is not None:
            resolved_pattern = self._resolve_targets_quant_method_metadata(
                prefix, layer_cls
            )
            if resolved_pattern is None:
                return None
            source, quant_key_str, target_pattern, quant_spec, table = resolved_pattern
        else:
            if issubclass(layer_cls, ParallelLMHead):
                source = OnlineQuantizationSource.lm_head
                quant_spec = self.args.lm_head
                table = _ONLINE_LINEAR_METHODS
            elif issubclass(layer_cls, LinearBase):
                source = OnlineQuantizationSource.linear
                quant_spec = self.args.linear
                table = _ONLINE_LINEAR_METHODS
            elif issubclass(layer_cls, RoutedExperts):
                source = OnlineQuantizationSource.moe
                quant_spec = self.args.moe
                table = _ONLINE_MOE_METHODS
            else:
                return None

            if self.is_ignored_layer(prefix):
                return None
            quant_key_str = str(quant_spec)
            target_pattern = None

        quant_method_cls = self._get_method_cls(quant_spec, table, layer_cls)
        if quant_method_cls is None:
            return None
        assert quant_spec is not None
        assert issubclass(quant_method_cls, (OnlineMoEMethodBase, OnlineLinearBase))
        if issubclass(layer_cls, ParallelLMHead) and not getattr(
            quant_method_cls, "supports_lm_head", False
        ):
            # Per-tensor reduces its amax across TP ranks and per-block assumes
            # 128-aligned shards, neither validated on a padded, sharded vocab.
            raise NotImplementedError(
                f"{prefix}: {quant_method_cls.__name__} does not support the "
                "lm_head (not validated on its padded, sharded vocab), use "
                "`fp8_per_channel` (or `fp8_per_channel_static` "
                "with `activation: null`), `nvfp4_weight_only`, "
                "`int4_per_group_32_asym`, `int8_per_channel_static` or "
                "`int8_per_group_32`."
            )
        explicit = "activation" in quant_spec.fields_set
        activation = (
            quant_spec.activation
            if explicit
            else getattr(quant_method_cls, "activation_quant_key", None)
        )
        if not issubclass(quant_method_cls, OnlineMoEMethodBase):
            # Linear methods opt in to activation overrides; an MoE method
            # leaves the request to its oracle, which applies and validates
            # `quantization_config.moe.activation` itself.
            activation = quant_method_cls.resolve_activation_quant_key(
                activation, explicit=explicit
            )
        quant_spec = QuantSpec(
            weight=quant_spec.weight,
            activation=activation,
            # Carried so `get_quant_method` can wrap the method in
            # `InputHadamardLinearMethod`.
            hadamard_size=quant_spec.hadamard_size,
        )
        return source, quant_key_str, target_pattern, quant_spec, quant_method_cls

    def _resolve_targets_quant_method_metadata(
        self, prefix: str, layer_cls: type[torch.nn.Module]
    ) -> (
        tuple[OnlineQuantizationSource, str, str, QuantSpec, dict[QuantKey, type]]
        | None
    ):
        """Resolve target-pattern quantization metadata and dispatch table.

        Args:
            prefix: Fully qualified layer name.
            layer_cls: Type of layer matched against configured target patterns.

        Returns:
            A tuple of source, quantization key string, target pattern, spec,
            and dispatch table. Returns None when no pattern applies or the
            layer is ignored.

        """
        assert self.args.targets is not None
        ignored = self.is_ignored_layer(prefix)
        matches = _find_matching_targets(
            prefix, self.args.targets, fused_mapping=self.packed_modules_mapping
        )
        if issubclass(layer_cls, ParallelLMHead):
            # Broad patterns keep meaning linear and MoE layers: a target
            # selects the lm_head only by naming it.
            head_name = prefix.rsplit(".", 1)[-1]
            matches = [pattern for pattern in matches if head_name in pattern]
        if ignored and matches:
            raise ValueError(
                f"Layer {prefix} matches both quantization_config.ignore "
                f"and quantization_config.targets ({matches}); a layer may "
                f"not be referenced by both."
            )
        if ignored or not matches:
            return None
        if len(matches) > 1:
            raise ValueError(
                f"Layer {prefix} matches multiple quantization_config."
                f"targets patterns: {matches}. Each layer may match at most "
                f"one target."
            )
        target_pattern = matches[0]
        self.matched_target_patterns.add(target_pattern)
        target = self.args.targets[target_pattern]
        if isinstance(target, str):
            shorthand = _ONLINE_SHORTHANDS[target]
            quant_key_str = target
            quant_spec = (
                shorthand.linear
                if issubclass(layer_cls, (LinearBase, ParallelLMHead))
                else shorthand.moe
            )
        else:
            quant_spec = target
            quant_key_str = str(quant_spec)
        if issubclass(layer_cls, (LinearBase, ParallelLMHead)):
            table = _ONLINE_LINEAR_METHODS
        elif issubclass(layer_cls, RoutedExperts):
            table = _ONLINE_MOE_METHODS
        else:
            raise ValueError(
                f"Layer {prefix} was matched by quantization_config.targets "
                f"({target_pattern}), but online quantization is not supported for "
                f"{layer_cls.__name__}."
            )
        if quant_spec is None:
            raise ValueError(
                f"targets pattern {target_pattern} = {target} does "
                f"not define a QuantSpec for {layer_cls.__name__} layers "
                f"(matched at {prefix})."
            )
        return (
            OnlineQuantizationSource.targets,
            quant_key_str,
            target_pattern,
            quant_spec,
            table,
        )

    def get_activation_override(
        self, layer_cls: type[torch.nn.Module], prefix: str
    ) -> QuantSpec | None:
        """Return this layer's explicit activation override, including `null`."""
        if self.args.targets is not None:
            matched = self._resolve_targets_quant_method_metadata(prefix, layer_cls)
            spec = matched[3] if matched is not None else None
        elif issubclass(layer_cls, RoutedExperts):
            spec = self.args.moe
        elif issubclass(layer_cls, ParallelLMHead):
            spec = self.args.lm_head
        elif issubclass(layer_cls, LinearBase):
            spec = self.args.linear
        else:
            return None
        return spec if spec is not None and "activation" in spec.fields_set else None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        # `targets` is exclusive with `linear`, `moe` and `lm_head`.
        resolved = self.resolve_quant_method_cls(type(layer), prefix)
        if resolved is not None:
            source, quant_key_str, target_pattern, quant_spec, quant_method_cls = (
                resolved
            )
            self.quantized_layers[prefix] = (
                source.value,
                quant_key_str,
                target_pattern,
            )
            assert issubclass(quant_method_cls, (OnlineMoEMethodBase, OnlineLinearBase))
            default = getattr(quant_method_cls, "activation_quant_key", None)
            if envs.VLLM_RELOAD_MODE == "direct":
                method = checkpoint_method(layer, quant_spec, default)
                if method is None:
                    raise NotImplementedError(
                        f"{prefix}: online {quant_key_str} does not support "
                        "VLLM_RELOAD_MODE=direct"
                    )
                return method
            kwargs: dict[str, Any] = {}
            if isinstance(layer, RoutedExperts):
                assert issubclass(quant_method_cls, OnlineMoEMethodBase)
                # `quant_spec.activation` is the key resolved for this layer
                # (its method default, or `quantization_config.moe.activation`),
                # which the MoE oracle uses to select a backend.
                kwargs["activation_quant_key"] = quant_spec.activation
                # The oracle tells a user request, which it must honour, from a
                # default it may fall back from, by reading the override. Expose
                # this layer's `targets` spec to it: the normalized `quant_spec`
                # marks an inferred default explicit too.
                override = self.get_activation_override(type(layer), prefix)
                with layer_target_spec_scope(override):
                    return quant_method_cls(moe=layer.moe_config, **kwargs)

            assert issubclass(quant_method_cls, OnlineLinearBase)
            if quant_method_cls.accepts_activation_override:
                kwargs["activation_quant_key"] = quant_spec.activation
            if quant_method_cls is Mxfp4OnlineLinearMethod:
                # The normalized spec also marks an inferred default explicit.
                override = self.get_activation_override(type(layer), prefix)
                with layer_target_spec_scope(override):
                    linear_method = quant_method_cls(**kwargs)
            else:
                linear_method = quant_method_cls(**kwargs)
            if quant_spec.hadamard_size is not None:
                return InputHadamardLinearMethod(
                    linear_method,
                    quant_spec.hadamard_size,
                    rotate_weight=True,
                )
            return linear_method

        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            # Only a request aimed at this layer applies (`moe` unless ignored, or
            # its `targets` entry), which the unquantized oracle then rejects.
            request = None
            if not self.is_ignored_layer(prefix):
                request = self.get_activation_override(type(layer), prefix)
            with layer_target_spec_scope(request or QuantSpec()):
                return UnquantizedFusedMoEMethod(layer.moe_config)
        return None
