# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch
from compressed_tensors import CompressionFormat
from compressed_tensors.quantization import (
    QuantizationStrategy,
    QuantizationType,
)

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (  # noqa
    WNA16_SUPPORTED_BITS,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _moe_projection_target(quant_config, layer: torch.nn.Module, layer_name: str):
    """Resolve complete checkpoint layouts before binding expert shards."""
    rules = quant_config._projection_resolver(layer)
    if rules.ignored:
        return None
    if not any(
        rule.startswith(("re:", f"{layer_name}."))
        for rule in (*rules.targets.targets, *rules.ignore.targets)
    ):
        return rules.default

    # A checkpoint can split gate and up, fuse them per expert, or stack all
    # experts. The mapping also associates each replica with its logical name.
    split: dict[tuple[int, str], str] = {}
    fused: dict[tuple[int, str], str] = {}
    stacked: dict[str, str] = {}
    names: dict[str, str] = {}
    for _, path, expert, shard in layer.get_expert_mapping(include_fused=True):
        suffix = path.removeprefix("experts.").removesuffix(".")
        names[path] = f"{layer_name}.{suffix}"
        index, _, projection = suffix.partition(".")
        if not index.isdecimal():
            stacked[shard] = path
        elif projection in (
            layer.ckpt_gate_proj_name,
            layer.ckpt_up_proj_name,
            layer.ckpt_down_proj_name,
        ):
            split[expert, shard] = path
        else:
            fused[expert, shard] = path

    if not split:
        return rules.default

    layouts = [tuple(dict.fromkeys(split.values()))]
    if fused:
        layouts.append(tuple(dict.fromkeys((split | fused).values())))
    if stacked and all(shard in stacked for _, shard in split):
        layouts.append(tuple(dict.fromkeys(stacked.values())))

    matches = {path: rules.resolve(name) for path, name in names.items()}
    primary = layouts[0]
    split_rules = {matches[path].path_rule for path in primary}
    incomplete = any(matches[path].priority == 0 for path in primary)

    # An alias can disambiguate the layout only if a rule singles it out or
    # the split names leave a gap. Rank a layout by its least specific match.
    # Equal priorities keep the loader's split-first order.
    choices = []
    for layout in layouts:
        first = matches[layout[0]].target
        if any(rules.key(matches[p].target) != rules.key(first) for p in layout):
            continue
        named = {matches[p].path_rule for p in layout} - {None}
        if layout != primary and not (named - split_rules or (named and incomplete)):
            continue
        if first is None and not named and any(m.target for m in matches.values()):
            continue
        choices.append((min(matches[p].priority for p in layout), first))

    if not choices:
        raise ValueError(
            f"All MoE projections must share a quantization scheme in {layer_name}."
        )
    chosen = max(choices, key=lambda entry: entry[0])[1]
    # Both loader entry points use this table. A known, compatible alias
    # can share a destination shard with an incompatible split projection.
    conflicts: dict[str | tuple[int, str], str | None] = {
        path: names[path] if rules.conflicts(match, chosen) else None
        for path, match in matches.items()
    }
    if any(conflicts.values()):
        for slot, path in split.items():
            conflicts[slot] = conflicts[path]
        layer.projection_conflicts = conflicts
    return chosen


class CompressedTensorsMoEMethod(FusedMoEMethodBase):
    @staticmethod
    def get_moe_method(
        quant_config: "CompressedTensorsConfig",  # type: ignore # noqa E501
        layer: torch.nn.Module,
        layer_name: str,
    ) -> FusedMoEMethodBase:
        target = _moe_projection_target(quant_config, layer, layer_name)
        if target is None:
            return UnquantizedFusedMoEMethod(layer.moe_config)
        scheme_dict = quant_config._scheme_for_target(target)

        # TODO: @dsikka: refactor this to use schemes as other kernels
        # are supported + check if the layer is being ignored.
        weight_quant = scheme_dict.get("weights")
        input_quant = scheme_dict.get("input_activations")
        format = scheme_dict.get("format")

        if quant_config._is_mxfp4_w4a8_fp8(weight_quant, input_quant):
            from .compressed_tensors_moe_w4a8_mxfp4 import (
                CompressedTensorsW4A8Mxfp4MoEMethod,
            )

            return CompressedTensorsW4A8Mxfp4MoEMethod(
                layer.moe_config,
                activation_key=quant_config._fp8_dynamic_input_key(input_quant),
            )

        if quant_config._is_mxfp4(weight_quant) and input_quant is None:
            from vllm.model_executor.layers.quantization.mxfp4 import (
                PackedMxfp4MoEMethod,
            )

            return PackedMxfp4MoEMethod(layer.moe_config)

        if quant_config._is_mxfp4(weight_quant):
            from .compressed_tensors_moe_w4a4_mxfp4 import (
                CompressedTensorsW4A4Mxfp4MoEMethod,
            )

            return CompressedTensorsW4A4Mxfp4MoEMethod(
                layer.moe_config, activation_key=kMxfp4Dynamic
            )

        if quant_config._is_mxfp6(weight_quant):
            from .compressed_tensors_moe_w6a8_mxfp6 import (
                CompressedTensorsW6A8Mxfp6MoEMethod,
            )

            if input_quant is not None and not (
                quant_config._is_mxfp8(input_quant) and input_quant.dynamic
            ):
                raise ValueError(
                    "MXFP6 MoE weights require 16-bit or dynamic MXFP8 "
                    f"activations, got {input_quant}"
                )
            return CompressedTensorsW6A8Mxfp6MoEMethod(
                layer.moe_config,
                activation_key=None if input_quant is None else kMxfp8Dynamic,
            )

        if quant_config._is_mxfp8(weight_quant):
            from .compressed_tensors_moe_w8a8_mxfp8 import (
                CompressedTensorsW8A8Mxfp8MoEMethod,
            )

            return CompressedTensorsW8A8Mxfp8MoEMethod(layer.moe_config)

        if quant_config._is_wNa16_group_channel(weight_quant, input_quant):
            valid_format_and_bits = (
                weight_quant.num_bits in WNA16_SUPPORTED_BITS
                and format == CompressionFormat.pack_quantized.value
            )

            if not valid_format_and_bits:
                raise ValueError(
                    "For Fused MoE layers, only format: "
                    f"{CompressionFormat.pack_quantized.value} "
                    f"and bits: {WNA16_SUPPORTED_BITS} is supported "
                    f"but got format: {CompressionFormat.pack_quantized.value} "
                    f"and bits: {weight_quant.num_bits}"
                )

            if current_platform.is_rocm():
                from vllm.platforms.rocm import on_gfx950

                moe_backend = get_current_vllm_config().kernel_config.moe_backend
                group_size = weight_quant.group_size or -1
                if (
                    weight_quant.strategy == QuantizationStrategy.GROUP
                    and weight_quant.type == QuantizationType.INT
                    and group_size == 32
                    and weight_quant.num_bits == 4
                    and not layer.moe_config.is_lora_enabled
                    and on_gfx950()
                    and moe_backend == "flydsl"
                ):
                    from .compressed_tensors_moe_w4a16_flydsl import (
                        CompressedTensorsW4A16FlydslMoEMethod,
                    )

                    logger.info_once("Using CompressedTensorsW4A16FlydslMoEMethod")
                    return CompressedTensorsW4A16FlydslMoEMethod(
                        weight_quant, input_quant, layer.moe_config
                    )
                elif moe_backend == "emulation":
                    logger.info_once(
                        "Using CompressedTensorsWNA16MoEMethod "
                        "(emulation backend requested)"
                    )

            from .compressed_tensors_moe_wna16 import (
                CompressedTensorsWNA16MoEMethod,
            )

            logger.info_once("Using CompressedTensorsWNA16MoEMethod")
            return CompressedTensorsWNA16MoEMethod(
                weight_quant,
                input_quant,
                layer.moe_config,
            )
        elif quant_config._is_nvfp4_format(weight_quant):
            from .compressed_tensors_moe_w4a4_nvfp4 import (
                CompressedTensorsW4A4Nvfp4MoEMethod,
            )

            _is_valid_nvfp4_activations = (
                quant_config._is_nvfp4_format(input_quant) or input_quant is None
            )
            if not _is_valid_nvfp4_activations:
                raise ValueError(
                    "For NVFP4 weights, input quantization must also be NVFP4 "
                    f"format or None for NVFP4A16, found {input_quant}"
                )
            return CompressedTensorsW4A4Nvfp4MoEMethod(
                layer.moe_config, layer_name, use_a16=(input_quant is None)
            )
        elif (
            quant_config._is_fp8_w8a8_sm90(weight_quant, input_quant)
            or quant_config._is_fp8_w8a8_sm100(weight_quant, input_quant)
            or quant_config._is_fp8_w8a8(weight_quant, input_quant)
        ):
            from .compressed_tensors_moe_w8a8_fp8 import (
                CompressedTensorsW8A8Fp8MoEMethod,
            )

            return CompressedTensorsW8A8Fp8MoEMethod(
                weight_quant, input_quant, layer.moe_config
            )
        elif quant_config._is_dynamic_token_w8a8(weight_quant, input_quant):
            from .compressed_tensors_moe_w8a8_int8 import (
                CompressedTensorsW8A8Int8MoEMethod,
            )

            return CompressedTensorsW8A8Int8MoEMethod(
                weight_quant, input_quant, layer.moe_config
            )
        elif quant_config._is_fp8_w4a8(weight_quant, input_quant):
            from .compressed_tensors_moe_w4a8_fp8 import (
                CompressedTensorsW4A8Fp8MoEMethod,
            )

            logger.info_once("Using CompressedTensorsW4A8Fp8MoEMethod")
            return CompressedTensorsW4A8Fp8MoEMethod(
                weight_quant, input_quant, layer.moe_config
            )
        elif quant_config._is_dynamic_token_w4a8_int(weight_quant, input_quant):
            from .compressed_tensors_moe_w4a8_int8 import (
                CompressedTensorsW4A8Int8MoEMethod,
            )

            return CompressedTensorsW4A8Int8MoEMethod(
                weight_quant, input_quant, layer.moe_config
            )
        else:
            raise RuntimeError(
                f"Unsupported FusedMoe scheme: {weight_quant}, {input_quant}"
            )
