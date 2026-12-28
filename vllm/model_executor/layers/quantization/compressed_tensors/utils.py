# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from types import MappingProxyType
from typing import NamedTuple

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
        self.targets = targets if isinstance(targets, Mapping) else frozenset(targets)

    @cached_property
    def patterns(self) -> list[str]:
        # compressed-tensors breaks ties between regexes in lexical order.
        return sorted(t for t in self.targets if t.startswith("re:"))

    def match_class(self, module: Module) -> str | None:
        """Match the most specific runtime class before checkpoint aliases."""
        classes = tuple(
            cls.__name__ for cls in module.__class__.__mro__ if issubclass(cls, Module)
        )
        for name in classes:
            if name in self.targets:
                return name
        # Runtime linears and fused experts both load Linear projections.
        if "Linear" in self.targets and (
            "LinearBase" in classes or "RoutedExperts" in classes
        ):
            return "Linear"
        # ParallelLMHead inherits VocabParallelEmbedding but projects logits.
        if (
            "Embedding" in self.targets
            and "VocabParallelEmbedding" in classes
            and "ParallelLMHead" not in classes
        ):
            return "Embedding"
        return None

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


class ProjectionMatch(NamedTuple):
    target: str | None
    path_rule: str | None

    @property
    def priority(self) -> int:
        # Exact path, regex, class default, then an untargeted projection.
        if self.path_rule is None:
            return int(self.target is not None)
        return 2 if self.path_rule.startswith("re:") else 3


class ProjectionResolver:
    """Resolve compressor rules on concrete checkpoint modules before fusion."""

    def __init__(
        self,
        module: Module,
        targets: Iterable[str],
        ignore: Iterable[str],
        scheme_key: Callable[[str], object],
        checkpoint: set[str] | None = None,
    ):
        self.targets = ProjectionMatcher(targets)
        self.ignore = ProjectionMatcher(ignore)
        self.default = self.targets.match_class(module)
        self.ignored = self.ignore.match_class(module) is not None
        self.scheme_key = scheme_key
        self.checkpoint = checkpoint
        self._keys: dict[str, object] = {}

    def resolve(self, name: str, fused_target: str | None = None) -> ProjectionMatch:
        """Return the effective target and the path rule that selected it."""
        excluded = self.ignore.match(name)
        if self.ignored or excluded is not None:
            return ProjectionMatch(None, excluded)
        rule = fused_target or self.targets.match(name)
        return ProjectionMatch(rule or self.default, rule)

    def key(self, target: str | None) -> object:
        if target is None:
            return None
        if target not in self._keys:
            self._keys[target] = self.scheme_key(target)
        return self._keys[target]

    def conflicts(self, match: ProjectionMatch, selected: str | None) -> bool:
        # A repacked layer may be described only by its original names.
        # Where one layout has no rule, the loader checks the tensor dtype.
        if match.path_rule is None and (match.target is None or selected is None):
            return False
        return self.key(match.target) != self.key(selected)

    def uniform(self, name: str, targets: list[str | None]) -> str | None:
        first = self.key(targets[0])
        for target in targets[1:]:
            if self.key(target) != first:
                raise ValueError(
                    f"Found different quantization schemes for the shards of "
                    f"{name} matching {targets[0]!r} and {target!r}. "
                    "vLLM requires all shards to use the same scheme."
                )
        return targets[0] if all(targets) else None

    def expert_target(
        self,
        name: str,
        layouts: list[list[tuple[str, ...]]],
        matches: dict[str, ProjectionMatch],
    ) -> str | None:
        """Resolve a stream without an index. Validate its keys on arrival."""
        choices = []
        for family in layouts:
            primary = family[0]
            primary_rules = {matches[p].path_rule for p in primary}
            incomplete = any(matches[p].priority == 0 for p in primary)
            for layout in family:
                first = matches[layout[0]].target
                if any(self.key(matches[p].target) != self.key(first) for p in layout):
                    continue
                named = {matches[p].path_rule for p in layout} - {None}
                if layout != primary and not (
                    named - primary_rules or (named and incomplete)
                ):
                    continue
                if (
                    first is None
                    and not named
                    and any(m.target for m in matches.values())
                ):
                    continue
                choices.append((min(matches[p].priority for p in layout), first))

        if not choices:
            raise ValueError(
                f"All MoE projections must share a quantization scheme in {name}."
            )
        return max(choices, key=lambda entry: entry[0])[1]

    def linear(self, name: str, shards: list[str]) -> str | None:
        if not shards:
            return self.resolve(name).target
        if self.checkpoint and name in self.checkpoint:
            if any(shard != name and shard in self.checkpoint for shard in shards):
                raise ValueError(f"Both fused and split weights found for {name}")
            return self.resolve(name).target
        split = self.checkpoint and all(s in self.checkpoint for s in shards)
        if self.ignored or (not split and self.ignore.match(name, shards)):
            return None
        direct = None if split else self.targets.match(name, shards)
        matches = [self.resolve(part, direct).target for part in shards]
        return self.uniform(name, matches)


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
    name = layer_name or ""
    resolver = ProjectionResolver(
        module, targets, ignore, scheme_key or (lambda _: None)
    )
    return resolver.linear(name, get_fused_shard_names(name, fused_mapping))
