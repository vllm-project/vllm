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


def _perturb_bytes(weight: torch.Tensor) -> None:
    """Add a random nonzero offset to every raw byte of ``weight``, in place.

    Byte arithmetic needs no dtype kernel (FP8 storage included), cannot
    round away at any magnitude, and adds a scalar, so no per-element
    temporaries are allocated. The offset is nonzero mod 256, so every
    byte changes and the parameter's digest is guaranteed to change.
    """
    offset = int(torch.randint(1, 256, ()).item())
    # A strided view cannot be reinterpreted as bytes in place, so perturb a
    # contiguous copy and write it back. Only the view's own elements change.
    data = weight if weight.is_contiguous() else weight.contiguous()
    data.view(-1).view(torch.uint8).add_(offset)
    if data is not weight:
        weight.copy_(data)


def randomize_weights(model: nn.Module) -> None:
    """Perturb every parameter so its digest no longer matches a baseline.

    ``zero_weights`` is reset-invariant for parameters that are already
    all-zero, so a weight update that omits such a parameter can still
    match the baseline. Randomized reset moves every supported parameter
    (scalars and small tensors included), so a later compare catches the
    omission. Buffers are left alone, and the default ``zero_weights``
    behavior is unchanged.
    """
    for _, weight in _weights(model):
        _perturb_bytes(weight.data)
