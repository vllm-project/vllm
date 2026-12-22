# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterable, Iterator, Mapping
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


def matches_projection(name: str, target: str, components: Iterable[str] = ()) -> bool:
    """A pattern matching a component applies to that component alone."""
    return is_equal_or_regex_match(name, target) and not any(
        is_equal_or_regex_match(part, target) for part in components
    )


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
        rules = tuple(ignore)
        if not rules:
            return False
        shards = get_fused_shard_names(layer_name, fused_mapping)
        if any(matches_projection(layer_name, rule, shards) for rule in rules):
            return True
        shards_ignored = [
            any(is_equal_or_regex_match(name, rule) for rule in rules)
            for name in shards
        ]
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
) -> str | None:
    """Resolve a compressed-tensors target, checking each fused shard.

    A target specific to the fused layer takes precedence. For each checkpoint
    projection, exact names take precedence over regexes and module defaults.
    If provided, `scheme_key` describes the settings the loader uses.
    """
    layer_name = layer_name or ""
    if isinstance(targets, Iterator):
        targets = tuple(targets)

    if layer_name in targets:
        return layer_name

    shards = get_fused_shard_names(layer_name, fused_mapping)
    # compressed-tensors breaks ties between regexes in lexical order.
    patterns = sorted(target for target in targets if target.startswith("re:"))
    # A broad regex can also match vLLM's synthetic fused name. Resolve it
    # per shard so that explicit checkpoint targets still take precedence.
    for pattern in patterns:
        if matches_projection(layer_name, pattern, shards):
            return pattern

    default = next(
        (
            target
            for target in targets
            if is_equal_or_regex_match(
                module.__class__.__name__, target, check_contains=True
            )
        ),
        None,
    )
    if not shards:
        return default

    def match_shard(name: str) -> str | None:
        if name in targets:
            return name
        return next((p for p in patterns if is_equal_or_regex_match(name, p)), default)

    matches = [match_shard(name) for name in shards]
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
