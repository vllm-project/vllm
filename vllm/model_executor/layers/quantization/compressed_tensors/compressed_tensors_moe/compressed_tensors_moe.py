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
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    matches_projection,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _moe_projection_targets(
    layer: torch.nn.Module, layer_name: str, targets: set[str], ignore: set[str]
) -> dict[str | None, str]:
    """Map each effective rule to one projection, retaining unmatched shards."""
    rules = targets | ignore
    if not any(rule.startswith(("re:", f"{layer_name}.")) for rule in rules):
        return {None: layer_name}

    # The loader maps a split projection, a fused projection and a stacked
    # tensor to the same shard. Replicas share the logical checkpoint path.
    indexed: dict[tuple[str, str], list[str]] = {}
    stacked: dict[str, str] = {}
    for _, path, _, shard in layer.get_expert_mapping(include_fused=True):
        suffix = path.removeprefix("experts.").removesuffix(".")
        name = f"{layer_name}.{suffix}"
        expert, _, _ = suffix.partition(".")
        if expert.isdecimal():
            names = indexed.setdefault((expert, shard), [])
            if name not in names:
                names.append(name)
        else:
            stacked[shard] = name

    # The loader lists fused aliases first. A regex matching a constituent
    # (e.g. up_proj$) must not spread to its siblings through gate_up_proj.
    children: dict[str, set[str]] = {}
    for (_, shard), names in indexed.items():
        names.reverse()
        if shard in stacked:
            names.append(stacked[shard])
        for i, name in enumerate(names):
            children.setdefault(name, set()).update(names[:i])

    patterns = sorted(rule for rule in rules if rule.startswith("re:"))
    matches = {
        name: [p for p in patterns if matches_projection(name, p, parts)]
        for name, parts in children.items()
    }

    def resolve(names: list[str]) -> str | None:
        # Ignore rules apply before target selection. Prefer the split name
        # when a regex matches both it and a fused alias.
        for rule_set in (ignore, targets):
            for name in names:
                if name in rule_set:
                    return name
            for name in names:
                for pattern in matches[name]:
                    if pattern in rule_set:
                        return pattern
        return None

    representatives: dict[str | None, str] = {}
    for names in indexed.values():
        representatives.setdefault(resolve(names), names[0])
    return representatives or {None: layer_name}


class CompressedTensorsMoEMethod(FusedMoEMethodBase):
    @staticmethod
    def get_moe_method(
        quant_config: "CompressedTensorsConfig",  # type: ignore # noqa E501
        layer: torch.nn.Module,
        layer_name: str,
    ) -> FusedMoEMethodBase:
        # RoutedExperts was made by combining multiple Linears so need to
        # make sure quantization config for Linear can target it
        quant_config._add_fused_moe_to_target_scheme_map()
        ignore = set(quant_config.ignore)
        targets = _moe_projection_targets(
            layer, layer_name, set(quant_config.target_scheme_map), ignore
        )

        def scheme_for(rule: str | None, name: str):
            if rule is None:
                return quant_config.get_scheme_dict(layer, name)
            if rule in ignore:
                return None
            return quant_config._scheme_for_target(rule)

        projections = iter(targets.items())
        target, first_name = next(projections)
        scheme_dict = scheme_for(target, first_name)
        key = quant_config._fused_scheme_key(scheme_dict)
        for target, name in projections:
            scheme = scheme_for(target, name)
            if quant_config._fused_scheme_key(scheme) != key:
                raise ValueError(
                    "All MoE projections must use the same quantization scheme, "
                    f"but {first_name} and {name} differ."
                )

        if scheme_dict is None:  # ignored layer
            return UnquantizedFusedMoEMethod(layer.moe_config)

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
