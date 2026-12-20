# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import regex as re

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

if TYPE_CHECKING:
    import torch

    from .inc import INCConfig


@dataclass(frozen=True, slots=True)
class INCLayerConfig:
    bits: int
    group_size: int | tuple[int, int]
    sym: bool
    packing_format: str
    backend: str
    data_type: str
    quantized: bool

    @property
    def is_gptq(self) -> bool:
        return "gptq" in self.packing_format or "gptq" in self.backend

    @property
    def is_awq(self) -> bool:
        return "awq" in self.packing_format or "awq" in self.backend

    @property
    def is_wna16_int(self) -> bool:
        return self.data_type == "int" and self.quantized

    @property
    def is_mxfp4(self) -> bool:
        return "mx_fp" in self.data_type and self.bits == 4

    @property
    def is_mxfp8(self) -> bool:
        return "mx_fp" in self.data_type and self.bits == 8

    @property
    def is_fp8_block(self) -> bool:
        return (
            self.data_type == "fp"
            and self.bits == 8
            and self.sym
            and self.quantized
            and self.packing_format == "auto_round:fp8"
            and isinstance(self.group_size, tuple)
            and len(self.group_size) == 2
        )


class INCConfigParser:
    _REGEX_SPECIAL_CHARS: frozenset[str] = frozenset(r"*+?^$()[]{}|\\")

    def __init__(self, config: "INCConfig") -> None:
        self._config = config

    @classmethod
    def _is_regex_pattern(cls, key: str) -> bool:
        return not cls._REGEX_SPECIAL_CHARS.isdisjoint(key)

    def resolve(self, layer: "torch.nn.Module", layer_name: str) -> INCLayerConfig:
        return self._resolve_raw(layer, layer_name)

    def get_layer_config(
        self, layer: "torch.nn.Module", layer_name: str
    ) -> tuple[int, int | tuple[int, int], bool]:
        layer_config = self.resolve(layer, layer_name)
        return layer_config.bits, layer_config.group_size, layer_config.sym

    def _resolve_raw(self, layer: "torch.nn.Module", layer_name: str) -> INCLayerConfig:
        regex_overrides: list[tuple[re.Pattern, Any]] | None = None

        def get_regex_overrides() -> list[tuple[re.Pattern, Any]]:
            nonlocal regex_overrides
            if regex_overrides is None:
                regex_overrides = []
                for pattern, candidate in (self._config.extra_config or {}).items():
                    if not isinstance(pattern, str) or not self._is_regex_pattern(
                        pattern
                    ):
                        continue
                    try:
                        regex_overrides.append((re.compile(pattern), candidate))
                    except re.error:
                        continue
            return regex_overrides

        def is_explicitly_configured(name: str) -> bool:
            """Return True if *name* has an explicit entry in extra_config,
            either via exact key match or via a regex pattern key."""
            if not self._config.extra_config:
                return False
            if name in self._config.extra_config:
                return True
            return any(
                compiled.search(name) is not None
                for compiled, _ in get_regex_overrides()
            )

        def get_config(name: str, quantized: bool = True) -> INCLayerConfig:
            overrides = self._config.extra_config or {}
            cfg = overrides.get(name)
            if cfg is None:
                for compiled, candidate in get_regex_overrides():
                    if compiled.search(name) is not None:
                        cfg = candidate
                        break
            cfg = cfg or {}
            bits = cfg.get("bits", self._config.weight_bits if quantized else 16)
            return INCLayerConfig(
                bits=bits,
                group_size=self._normalize_group_size(
                    cfg.get("group_size", self._config.group_size if quantized else -1)
                ),
                sym=cfg.get("sym", self._config.sym if quantized else True),
                packing_format=cfg.get("packing_format", self._config.packing_format),
                backend=cfg.get("backend", self._config.backend),
                data_type=self._config._normalize_data_type(
                    cfg.get("data_type", self._config.data_type)
                ),
                quantized=bits < 16,
            )

        if self._config.extra_config and layer_name in self._config.extra_config:
            return get_config(layer_name)

        # Suffix match: handle cases where extra_config keys use short names
        # (e.g. "lm_head") but the layer_name is fully qualified
        # (e.g. "model.language_model.lm_head") due to model nesting.
        if self._config.extra_config:
            for cfg_key in self._config.extra_config:
                if layer_name.endswith(f".{cfg_key}"):
                    return get_config(cfg_key)

        quantized = not isinstance(layer, ParallelLMHead)
        if self._config.block_name_to_quantize:
            quantized = any(
                layer_name.startswith(name)
                for name in self._config.block_name_to_quantize
            )

        if (
            self._config.extra_config
            and layer_name
            and isinstance(layer, RoutedExperts)
        ):
            sub_names = self._routed_experts_sub_names(
                layer,
                layer_name,
                self._config.extra_config,
                get_regex_overrides(),
            )
            if sub_names:
                sub_configs = [get_config(name, quantized) for name in sub_names]
                if all(not cfg.quantized for cfg in sub_configs):
                    return sub_configs[0]
                if len(set(sub_configs)) == 1:
                    return sub_configs[0]
                raise ValueError(
                    f"Fused MoE layer '{layer_name}' requires "
                    f"consistent quant config for all sub-layers"
                )

        if self._config.extra_config:
            for fusion_key, sub_keys in self._config.packed_modules_mapping.items():
                if fusion_key in layer_name and layer_name.count(fusion_key) == 1:
                    sub_names = [
                        layer_name.replace(fusion_key, sub_key) for sub_key in sub_keys
                    ]
                    # Only trigger if at least one sub_name is explicitly
                    # configured in extra_config (via exact match or regex).
                    # This prevents false matches when a short fusion_key
                    # (e.g. "qkv") is merely a substring of a longer layer
                    # name (e.g. "in_proj_qkvz") and none of the generated
                    # sub_names are actually configured.
                    if not any(is_explicitly_configured(n) for n in sub_names):
                        continue
                    sub_configs = [get_config(name, quantized) for name in sub_names]
                    if len(set(sub_configs)) == 1:
                        return sub_configs[0]
                    raise ValueError(
                        f"Fused module '{layer_name}' requires "
                        f"consistent quant config for {sub_names}"
                    )

        return get_config(layer_name, quantized)

    @classmethod
    def _routed_experts_sub_names(
        cls,
        layer: RoutedExperts,
        layer_name: str,
        overrides: dict[str, Any],
        regex_overrides: list[tuple[re.Pattern, Any]],
    ) -> list[str]:
        prefix_dot = f"{layer_name}."
        literal_children = [
            key
            for key in overrides
            if isinstance(key, str)
            and key.startswith(prefix_dot)
            and not cls._is_regex_pattern(key)
        ]
        # Regexes matching layer_name itself apply uniformly unless overridden
        # by a literal child key or a sub-layer-specific regex.
        sub_regexes = [
            pattern
            for pattern, _ in regex_overrides
            if pattern.search(layer_name) is None
        ]
        if not literal_children and not sub_regexes:
            return []

        num_experts = layer.moe_config.num_logical_experts
        gate_proj = layer.ckpt_gate_proj_name
        up_proj = layer.ckpt_up_proj_name
        down_proj = layer.ckpt_down_proj_name

        if up_proj is None:
            gate_up = None
            stacked_projs: list[str] | None = [gate_proj, down_proj]
        else:
            gate_up = {
                ("gate_proj", "up_proj"): "gate_up_proj",
                ("w1", "w3"): "w13",
            }.get((gate_proj, up_proj))
            stacked_projs = [gate_up, down_proj] if gate_up is not None else None

        stacked = [f"{layer_name}.{p}" for p in stacked_projs] if stacked_projs else []
        gu_names = [
            f"{layer_name}.{i}.{p}"
            for i in range(num_experts)
            for p in (gate_proj, up_proj)
            if p is not None
        ]
        down_names = [f"{layer_name}.{i}.{down_proj}" for i in range(num_experts)]
        fused_gu_names = (
            [f"{layer_name}.{i}.{gate_up}" for i in range(num_experts)]
            if gate_up is not None
            else []
        )
        unfused = gu_names + down_names
        per_expert_fused = fused_gu_names + down_names if gate_up is not None else []

        literal_set = set(literal_children)
        stacked_lit = any(n in literal_set for n in stacked)
        fused_gu_lit = any(n in literal_set for n in fused_gu_names)
        unfused_gu_lit = any(n in literal_set for n in gu_names)
        down_lit = any(n in literal_set for n in down_names)

        def any_sub_regex(names: list[str]) -> bool:
            return bool(sub_regexes) and any(
                p.search(n) is not None for n in names for p in sub_regexes
            )

        selected: list[str] = []
        if stacked_lit and not unfused_gu_lit and not down_lit and not fused_gu_lit:
            selected = stacked
        elif fused_gu_lit and not unfused_gu_lit and not stacked_lit:
            selected = per_expert_fused
        elif not stacked_lit and not fused_gu_lit:
            unfused_gu_hit = unfused_gu_lit or any_sub_regex(gu_names)
            fused_gu_hit = not unfused_gu_hit and any_sub_regex(fused_gu_names)
            if fused_gu_hit:
                selected = per_expert_fused
            elif unfused_gu_hit or down_lit or any_sub_regex(down_names):
                selected = unfused
            elif any_sub_regex(stacked):
                selected = stacked
        else:
            # Conflicting literal layouts (e.g. stacked + per-expert keys).
            if stacked_lit:
                selected.extend(stacked)
            if fused_gu_lit:
                selected.extend(per_expert_fused)
            if unfused_gu_lit or down_lit:
                selected.extend(unfused)

        if not literal_children:
            return selected

        # Include any unrecognized literal child keys alongside layer_name
        # (when no known layout matched) so partial overrides fail closed.
        seen = set(selected)
        extra_literals = [k for k in literal_children if k not in seen]
        if extra_literals:
            if not selected:
                selected = [layer_name]
            selected = selected + extra_literals
        return selected

    @staticmethod
    def _normalize_group_size(
        group_size: int | list[int] | tuple[int, int],
    ) -> int | tuple[int, int]:
        """Normalize INC group_size into either an int or a 2-D int tuple."""
        if isinstance(group_size, (list, tuple)):
            if len(group_size) != 2 or not all(
                isinstance(value, int) for value in group_size
            ):
                raise ValueError(
                    "INC block-wise FP8 requires group_size to be a 2-D "
                    f"integer sequence, but found {group_size!r}."
                )
            return (group_size[0], group_size[1])

        if not isinstance(group_size, int):
            raise ValueError(
                "INC group_size must be an int or a 2-D integer sequence, "
                f"but found {type(group_size).__name__}."
            )

        return group_size
