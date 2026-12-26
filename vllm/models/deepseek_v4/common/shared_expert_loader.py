# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct-reload-safe padded shared-expert weight loader for DeepSeek-V4/V4.1."""

import torch
import torch.nn as nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.utils.math_utils import cdiv


def load_padded_shared_expert_weight(
    quant_config: QuantizationConfig | None,
    name: str,
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: int | None = None,
) -> bool:
    """Load a TP-padded block-FP8 shared-expert weight via pure narrow+copy_.

    Returns False when no padding is needed so the standard loader runs.
    Flags `param.fill_on_reload = True` so direct reload and load plans keep
    the padded tail zeroed without `torch.cat` allocations.
    """
    if loaded_weight.ndim < 2:
        return False
    block_size = getattr(quant_config, "weight_block_size", None)
    assert block_size is not None
    step = 1 if name.endswith(("weight_scale_inv", "weight_scale")) else block_size[0]
    dim = 1 if ".down_proj." in name else 0
    tp_size = get_tensor_model_parallel_world_size()
    mult = tp_size * step
    total_unpadded = loaded_weight.shape[dim]
    padded_total = cdiv(total_unpadded, mult) * mult
    if padded_total == total_unpadded:
        return False
    param.fill_on_reload = True
    shard_size = padded_total // tp_size
    dest = (
        param.data.narrow(0, shard_id * shard_size, shard_size)
        if shard_id is not None
        else param.data
    )
    assert dest.shape[dim] == shard_size, (
        f"Expected padded shard size {shard_size} on dim {dim} for {name}, "
        f"got {tuple(dest.shape)}"
    )
    start = get_tensor_model_parallel_rank() * shard_size
    valid = max(0, min(shard_size, total_unpadded - start))
    if valid > 0:
        dest.narrow(dim, 0, valid).copy_(loaded_weight.narrow(dim, start, valid))
    if valid < shard_size:
        dest.narrow(dim, valid, shard_size - valid).zero_()
    return True
