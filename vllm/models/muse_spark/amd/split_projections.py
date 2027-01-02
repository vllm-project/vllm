# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two expert projections of Muse Spark split over the tensor parallel ranks."""

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig


def gather_columns(shard: torch.Tensor) -> torch.Tensor:
    """Concatenate the column block of every tensor parallel rank, in rank order."""
    tp_size = get_tensor_model_parallel_world_size()
    num_tokens, shard_size = shard.shape
    gathered = tensor_model_parallel_all_gather(shard, dim=0)
    return (
        gathered.view(tp_size, num_tokens, shard_size)
        .transpose(0, 1)
        .reshape(num_tokens, tp_size * shard_size)
    )


def pooled_rows(pooler: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The pooler's output for every row: this rank's column block, then the
    blocks of all ranks in rank order."""
    return gather_columns(pooler(hidden_states)[0])


def unpool_rows(unpooler: torch.nn.Module, experts_out: torch.Tensor) -> torch.Tensor:
    """The unpooler's output summed over the ranks. A row-parallel layer multiplies
    only the input columns of its rank and leaves the choice of them to the
    caller, so this takes the rank's block of the input. The input must already be
    summed over the ranks: every rank needs the complete values of its own
    columns. The all-reduce of the unpooler then sums only the partial outputs of
    the unpooler."""
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size == 1:
        return unpooler(experts_out)[0]
    width = experts_out.shape[-1] // tp_size
    start = get_tensor_model_parallel_rank() * width
    block = experts_out[..., start : start + width]
    return unpooler(block)[0]


def require_unquantized(
    layer: LinearBase,
    checkpoint_name: str,
    quant_config: QuantizationConfig | None,
    switch: str,
) -> None:
    """Refuse the split of a projection that is quantized online or in the checkpoint.

    `checkpoint_name` is the module name that the exclude list of the checkpoint uses:
    the mapper of the quantization config renames only names that end in a parameter,
    so the list keeps the module names of the checkpoint for the two projections."""
    # `layer` was built with the online part of the quantization config.
    quantized = not isinstance(layer.quant_method, UnquantizedLinearMethod)
    # A config that is only online has no checkpoint part.
    if quant_config is not None and not isinstance(
        quant_config, OnlineQuantizationConfig
    ):
        target = getattr(quant_config, "get_quant_method_target", None)
        if target is None:
            raise ValueError(
                f"{switch} cannot tell whether {layer.prefix} is quantized in the "
                f"checkpoint: {type(quant_config).__name__} does not say."
            )
        quantized |= target(checkpoint_name, type(layer))[2] is not (
            UnquantizedLinearMethod
        )
    if quantized:
        raise ValueError(
            f"{switch} takes only BF16 projections, but {layer.prefix} "
            f"({checkpoint_name} in the checkpoint) is quantized."
        )
