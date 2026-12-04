# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-parameter weight digests and reset, for verifying weight updates."""

import hashlib
from collections.abc import Iterator

import torch
import torch.nn as nn
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from vllm.model_executor.parameter import SharedWeightParameter


def _tensors(name: str, tensor: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    # Both keep their bytes in inner tensors (e.g. TorchAO's qdata and scale).
    if isinstance(tensor, SharedWeightParameter):
        for index, partition in tensor.partitions.items():
            yield from _tensors(f"{name}.{index}", partition)
    elif is_traceable_wrapper_subclass(tensor):
        for attr in tensor.__tensor_flatten__()[0]:
            yield from _tensors(f"{name}.{attr}", getattr(tensor, attr))
    else:
        yield name, tensor


def _weights(model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    for name, param in model.named_parameters():
        yield from _tensors(name, param)


def compute_tensor_digests(model: nn.Module) -> dict[str, str]:
    return {
        name: hashlib.sha256(
            weight.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
        ).hexdigest()
        for name, weight in _weights(model)
    }


def zero_weights(model: nn.Module) -> None:
    for _, weight in _weights(model):
        weight.data.zero_()


def randomize_weights(model: nn.Module) -> None:
    """Perturb every parameter away from its current value.

    ``zero_weights`` is reset-invariant for parameters that are already
    all-zero, so a weight update that omits such a parameter can still
    match the baseline. Randomized reset guarantees every supported
    parameter (scalars and small tensors included) moves, so a later
    compare catches the omission. Buffers are left alone, and the
    default ``zero_weights`` behavior is unchanged.
    """
    for _, weight in _weights(model):
        delta = torch.randn(weight.shape, dtype=torch.float32, device=weight.device)
        # Keep |delta| >= 1 before the cast so every parameter moves,
        # even scalars, small tensors, and low-precision or integer
        # storage where a sub-1 delta could vanish.
        delta = torch.where(delta >= 0, delta + 1.0, delta - 1.0)
        weight.data.add_(delta.to(weight.dtype))
