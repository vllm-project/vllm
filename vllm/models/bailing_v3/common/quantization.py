# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing FP8 exclusions, scale mapping and tensor-parallel padding."""

from collections.abc import Iterable
from math import lcm
from typing import TypeGuard

import regex as re
import torch
from transformers.configuration_utils import PreTrainedConfig

from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.models.utils import WeightsMapper
from vllm.utils.math_utils import cdiv, round_up


def _is_block_fp8_config(
    quant_config: QuantizationConfig | None,
) -> TypeGuard[Fp8Config]:
    return (
        isinstance(quant_config, Fp8Config)
        and quant_config.weight_block_size is not None
    )


def _configure_ling_fp8_quant_config(
    quant_config: QuantizationConfig | None,
    config: PreTrainedConfig,
) -> None:
    if not _is_block_fp8_config(quant_config):
        return

    quant_config.ignored_layers_match_mode = "suffix"
    ignored_layers = list(quant_config.ignored_layers or [])
    for layer in list(ignored_layers):
        if layer.endswith(("self_attn.indexer", "attention.indexer")):
            for child in ("wq_b", "wk"):
                child_layer = f"{layer}.{child}"
                if child_layer not in ignored_layers:
                    ignored_layers.append(child_layer)
    quant_config.ignored_layers = ignored_layers
    hf_quant_config = getattr(config, "quantization_config", None)
    if hf_quant_config is None:
        vllm_config = get_current_vllm_config_or_none()
        model_config = getattr(vllm_config, "model_config", None)
        hf_quant_config = getattr(
            getattr(model_config, "hf_config", None), "quantization_config", None
        )
    if not isinstance(hf_quant_config, dict):
        return

    e8m0 = hf_quant_config.get("scale_fmt") == "ue8m0"
    setattr(quant_config, "is_scale_e8m0", e8m0)  # noqa: B010

    routed_quant_method = hf_quant_config.get("routed_experts_quant_method")
    if routed_quant_method is None:
        return
    if routed_quant_method != "mxfp4":
        raise ValueError(
            f"Unsupported routed experts quantization: {routed_quant_method!r}"
        )

    quant_config.store_dtype = "mxfp4"


_LING_MXFP4_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_regex={
        re.compile(
            r"(\.mlp\.experts\.\d+\."
            r"(?:gate_proj|up_proj|down_proj)\.weight_scale)_inv$"
        ): r"\1"
    }
)


def _maybe_remap_ling_mxfp4_weight_names(
    weights: Iterable[tuple[str, torch.Tensor]],
    quant_config: QuantizationConfig | None,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Map Ling's MXFP4 expert scales to Mxfp4MoEMethod parameters."""
    if isinstance(quant_config, Fp8Config) and quant_config.store_dtype == "mxfp4":
        return _LING_MXFP4_WEIGHTS_MAPPER.apply(weights)
    return weights


def _is_fp8_module_excluded(
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> bool:
    """Match Ling's abbreviated FP8 exclusions against mapped vLLM prefixes."""
    if not _is_block_fp8_config(quant_config):
        return False

    return is_layer_skipped(
        prefix=prefix,
        ignored_layers=quant_config.ignored_layers,
        fused_mapping=quant_config.packed_modules_mapping,
        match_mode=quant_config.ignored_layers_match_mode,
    )


def _get_block_fp8_mlp_padded_intermediate_size(
    quant_config: QuantizationConfig | None,
    intermediate_size: int,
    prefix: str,
) -> int:
    """Pad a block-FP8 MLP so each TP shard contains whole quant blocks."""
    if not _is_block_fp8_config(quant_config):
        return intermediate_size
    block_size = quant_config.weight_block_size
    assert block_size is not None

    alignments: list[int] = []
    if not _is_fp8_module_excluded(quant_config, f"{prefix}.gate_up_proj"):
        alignments.append(int(block_size[0]))
    if not _is_fp8_module_excluded(quant_config, f"{prefix}.down_proj"):
        alignments.append(int(block_size[1]))
    if not alignments:
        return intermediate_size

    return round_up(
        intermediate_size, get_tensor_model_parallel_world_size() * lcm(*alignments)
    )


def _maybe_pad_block_fp8_shared_expert_checkpoint_tensor(
    quant_config: QuantizationConfig | None,
    config: PreTrainedConfig,
    name: str,
    loaded_weight: torch.Tensor,
) -> torch.Tensor:
    """Pad shared expert weights and scales before tensor-parallel sharding."""
    if ".mlp.shared_experts." not in name or not _is_block_fp8_config(quant_config):
        return loaded_weight

    shared_prefix = name.split(".shared_experts.", 1)[0] + ".shared_experts"
    intermediate_size = (
        config.moe_shared_expert_intermediate_size * config.num_shared_experts
    )
    padded_intermediate_size = _get_block_fp8_mlp_padded_intermediate_size(
        quant_config, intermediate_size, shared_prefix
    )
    if padded_intermediate_size == intermediate_size:
        return loaded_weight

    if ".down_proj." in name:
        if name.endswith(".bias"):
            return loaded_weight
        dim = 1
        logical_shards = 1
    elif any(
        projection in name
        for projection in (".gate_proj.", ".up_proj.", ".gate_up_proj.")
    ):
        dim = 0
        logical_shards = 2 if ".gate_up_proj." in name else 1
    else:
        return loaded_weight

    if name.endswith(".weight_scale_inv"):
        assert quant_config.weight_block_size is not None
        block = int(quant_config.weight_block_size[dim])
        intermediate_size = cdiv(intermediate_size, block)
        padded_intermediate_size = cdiv(padded_intermediate_size, block)
    elif not name.endswith((".weight", ".bias")):
        return loaded_weight

    current_size = loaded_weight.shape[dim]
    if current_size % logical_shards != 0:
        raise ValueError(
            f"Cannot split {name} dimension {current_size} into "
            f"{logical_shards} logical shards."
        )
    current_shard_size = current_size // logical_shards
    if current_shard_size == padded_intermediate_size:
        return loaded_weight
    if current_shard_size != intermediate_size:
        raise ValueError(
            f"Cannot pad {name}: expected each logical intermediate dimension "
            f"to be {intermediate_size}, but got {current_shard_size}."
        )

    pad_shape = list(loaded_weight.shape)
    pad_shape[dim] = padded_intermediate_size - intermediate_size
    padding = loaded_weight.new_zeros(pad_shape)
    if logical_shards == 2:
        gate, up = loaded_weight.chunk(2, dim=dim)
        return torch.cat((gate, padding, up, padding), dim=dim)
    return torch.cat((loaded_weight, padding), dim=dim)
