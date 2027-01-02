# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn as nn

from vllm import envs
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.platforms import current_platform
from vllm.utils.math_utils import next_power_of_2

_lora_aux_cuda_stream: torch.cuda.Stream | None = None


def _get_lora_aux_cuda_stream() -> torch.cuda.Stream | None:
    global _lora_aux_cuda_stream
    if _lora_aux_cuda_stream is None and current_platform.is_cuda_alike():
        _lora_aux_cuda_stream = torch.cuda.Stream()
    return _lora_aux_cuda_stream


class LoRAMappingType(Enum):
    LANGUAGE = 1
    TOWER = 2
    CONNECTOR = 3


@dataclass(slots=True)
class LoRAMapping:
    index_mapping: tuple[int, ...]
    prompt_mapping: tuple[int, ...]
    is_prefill: bool = False
    type: LoRAMappingType = LoRAMappingType.LANGUAGE

    def __post_init__(self):
        self.index_mapping = tuple(self.index_mapping)
        self.prompt_mapping = tuple(self.prompt_mapping)


def _get_lora_device(base_layer: nn.Module) -> torch.device:
    # code borrowed from https://github.com/fmmoret/vllm/blob/fm-support-lora-on-quantized-models/vllm/lora/layers.py#L34
    """Returns the device for where to place the LoRA tensors."""
    if hasattr(base_layer, "routed_experts"):
        base_layer = base_layer.routed_experts

    # unquantizedLinear
    if hasattr(base_layer, "weight"):
        return base_layer.weight.device
    # Compressed Tensor
    elif hasattr(base_layer, "weight_packed"):
        return base_layer.weight_packed.device
    # GPTQ/AWQ
    elif hasattr(base_layer, "qweight"):
        return base_layer.qweight.device
    # INC WNA16 (AutoRound)
    elif hasattr(base_layer, "ark_linear"):
        return base_layer.ark_linear.qweight.device
    # MoE layer
    elif hasattr(base_layer, "w2_weight"):
        return base_layer.w2_weight.device
    # MoE Compressed Tensor
    elif hasattr(base_layer, "w2_weight_packed"):
        return base_layer.w2_weight_packed.device
    # MoE GPTQ/AWQ/GGUF
    elif hasattr(base_layer, "w2_qweight"):
        return base_layer.w2_qweight.device
    else:
        raise ValueError(f"Unsupported base layer: {base_layer}")


def _not_fully_sharded_can_replace(can_replace):
    """Decorator which adds the condition of not using fully sharded loras
    intended to wrap can_replace_layer()
    """

    def dec(*args, **kwargs):
        decorate = kwargs.pop("decorate") if "decorate" in kwargs else True
        condition = not kwargs["lora_config"].fully_sharded_loras if decorate else True
        return can_replace(*args, **kwargs) and condition

    return dec


def _fully_sharded_can_replace(can_replace):
    """Decorator which adds the condition of fully sharded loras
    intended to wrap can_replace_layer()
    """

    def dec(*args, **kwargs):
        return (
            can_replace(*args, **kwargs)
            and kwargs["lora_config"].fully_sharded_loras
            # The shards of LoRA A are gathered across the whole TP group.
            and not 1
            < kwargs["source_layer"].tp_size
            < get_tensor_model_parallel_world_size()
        )

    return dec


def try_get_optimal_moe_lora_config(
    op_type: str,
    num_experts: int,
    hidden_size: int,
    moe_intermediate_size: int,
    rank: int,
    top_k: int,
    dtype: str | None,
    M: int,
    num_slices: int = 1,
    max_loras: int = 1,
) -> dict[str, int | None]:
    from vllm.lora.ops.triton_ops.utils import (
        FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS,
        get_fused_moe_lora_two_kernel_config,
    )

    if envs.VLLM_BATCH_INVARIANT or M <= FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS:
        features = (hidden_size, moe_intermediate_size)
        if op_type.startswith("fused_moe_lora_w2"):
            features = features[::-1]
        return dict(
            get_fused_moe_lora_two_kernel_config(
                op_type,
                M,
                top_k,
                num_experts,
                max_loras,
                num_slices,
                *features,
                rank,
            )
        )
    # LoRA shrink/expand operates on bf16/fp16 adapters regardless of the
    # base MoE weight's block-wise quantization, so block_shape is omitted
    # from the config lookup — the non-quantized branch in get_default_config
    # ignores it anyway.
    w1_shape = (num_experts, num_slices * moe_intermediate_size, hidden_size)
    w2_shape = (num_experts, hidden_size, moe_intermediate_size)
    raw_config = try_get_optimal_moe_config(w1_shape, w2_shape, top_k, dtype, M)
    config: dict[str, int | None] = dict(raw_config)
    # Tokens are bucketed per (lora, expert), so size BLOCK_SIZE_M to the
    # bucket occupancy instead of the base MoE's per-expert occupancy.
    bucket_tokens = 2 * M * top_k // (num_experts * max_loras)
    config["BLOCK_SIZE_M"] = min(max(next_power_of_2(bucket_tokens), 16), 64)
    if op_type in [
        "fused_moe_lora_w13_shrink",
        "fused_moe_lora_w2_shrink",
    ]:
        block_size_n = config.get("BLOCK_SIZE_N")
        config["BLOCK_SIZE_N"] = min(
            block_size_n if block_size_n is not None else 64,
            next_power_of_2(rank),
        )
    elif op_type in [
        "fused_moe_lora_w13_expand",
        "fused_moe_lora_w2_expand",
    ]:
        block_size_k = config.get("BLOCK_SIZE_K")
        config["BLOCK_SIZE_K"] = max(
            16,
            min(
                block_size_k if block_size_k is not None else 32,
                next_power_of_2(rank),
            ),
        )
    return config
