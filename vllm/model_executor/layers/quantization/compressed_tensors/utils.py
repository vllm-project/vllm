# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Collection, Iterable, Mapping
from functools import cached_property
from types import MappingProxyType

from compressed_tensors import CompressionFormat
from compressed_tensors.quantization import QuantizationStrategy
from torch.nn import Module

from vllm.model_executor.layers.quantization.utils.config_utils import (
    find_matching_patterns,
    get_fused_shard_names,
    is_equal_or_regex_match,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    PerTensorScaleParameter,
)

# Maps quantization strategy to the corresponding scale parameter type.
# Shared across compressed-tensor scheme classes (w8a16_fp8, w8a8_fp8, …).
STRATEGY_TO_PARAMETER_TYPE = {
    QuantizationStrategy.BLOCK: BlockQuantScaleParameter,
    QuantizationStrategy.CHANNEL: ChannelQuantScaleParameter,
    QuantizationStrategy.TENSOR: PerTensorScaleParameter,
}

# Maps quantization strategy to the vLLM weight-quant key used for
# kernel selection.  Shared across compressed-tensor scheme classes.
STRATEGY_TO_WEIGHT_QUANT_KEY = {
    QuantizationStrategy.BLOCK: kFp8Static128BlockSym,
    QuantizationStrategy.CHANNEL: kFp8StaticChannelSym,
    QuantizationStrategy.TENSOR: kFp8StaticTensorSym,
}


def is_activation_quantization_format(format: str) -> bool:
    _ACTIVATION_QUANTIZATION_FORMATS = [
        CompressionFormat.naive_quantized.value,
        CompressionFormat.int_quantized.value,
        CompressionFormat.float_quantized.value,
        CompressionFormat.nvfp4_pack_quantized.value,
    ]
    return format in _ACTIVATION_QUANTIZATION_FORMATS


class ProjectionMatcher:
    """Resolve checkpoint names and their aliases with the same rule order."""

    def __init__(self, targets: Iterable[str]):
        self.targets = targets if isinstance(targets, Collection) else tuple(targets)

    @cached_property
    def patterns(self) -> list[str]:
        # compressed-tensors breaks ties between regexes in lexical order.
        return sorted(t for t in self.targets if t.startswith("re:"))

    def match_class(self, module: Module) -> str | None:
        """Match the module's class hierarchy separately from checkpoint paths."""
        classes = {
            cls.__name__ for cls in module.__class__.__mro__ if issubclass(cls, Module)
        }
        if "LinearBase" in classes:
            classes.add("Linear")
        matched = min((name for name in classes if name in self.targets), default=None)
        # RoutedExperts combines the checkpoint's Linear projections.
        if matched is None and "RoutedExperts" in classes and "Linear" in self.targets:
            return "Linear"
        return matched

    def match(self, name: str, components: Iterable[str] = ()) -> str | None:
        if name in self.targets:
            return name
        for pattern in self.patterns:
            # A broad regex can also match a fused name. Apply it only to
            # matching components so it cannot spread to sibling projections.
            if is_equal_or_regex_match(name, pattern) and not any(
                is_equal_or_regex_match(part, pattern) for part in components
            ):
                return pattern
        return None


def should_ignore_layer(
    layer_name: str | None,
    ignore: Iterable[str] = tuple(),
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
    use_fnmatch: bool = False,
) -> bool:
    if layer_name is None:
        return False
    if use_fnmatch:
        matches = find_matching_patterns(
            layer_name, ignore, fused_mapping, use_fnmatch=True
        )
        shards_ignored = [bool(match) for match in matches]
    else:
        rules = ProjectionMatcher(ignore)
        if not rules.targets:
            return False
        shards = get_fused_shard_names(layer_name, fused_mapping)
        if rules.match(layer_name, shards) is not None:
            return True
        shards_ignored = [rules.match(name) is not None for name in shards]
    if any(shards_ignored) and not all(shards_ignored):
        raise ValueError(
            f"Found different quantization schemes for the shards of "
            f"{layer_name}. vLLM requires all to use the same scheme."
        )
    return bool(shards_ignored) and all(shards_ignored)


def find_matched_target(
    layer_name: str | None,
    module: Module,
    targets: Iterable[str],
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
    *,
    scheme_key: Callable[[str], object] | None = None,
    ignore: Iterable[str] = (),
) -> str | None:
    """Resolve a compressed-tensors target, checking each fused shard.

    A target specific to the fused layer takes precedence. For each checkpoint
    projection, exact names take precedence over regexes and module defaults.
    If provided, `scheme_key` describes the settings the loader uses.
    """
    layer_name = layer_name or ""
    rules = ProjectionMatcher(targets)
    excluded = ProjectionMatcher(ignore)
    shards = get_fused_shard_names(layer_name, fused_mapping)
    if excluded.match_class(module) or excluded.match(layer_name, shards):
        return None
    direct = rules.match(layer_name, shards)
    if not shards:
        return direct or rules.match_class(module)

    # An ignored shard and an untargeted shard both stay unquantized.
    default = rules.match_class(module)
    matches = [
        None if excluded.match(name) else direct or rules.match(name) or default
        for name in shards
    ]
    if scheme_key is not None and len(set(matches)) > 1:
        keys = [
            scheme_key(target) if target is not None else None for target in matches
        ]
        if any(key != keys[0] for key in keys[1:]):
            raise ValueError(
                f"Found different quantization schemes for the shards of "
                f"{layer_name} matching {matches}. "
                "vLLM requires all shards to use the same scheme."
            )
    return matches[0] if all(matches) else None
