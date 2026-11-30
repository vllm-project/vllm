# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-parameter weight digests and reset, for verifying weight updates."""

import hashlib
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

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


_NUM_THREADS = 16
_CHUNK_BYTES = 16 << 20
_local = threading.local()


def _is_accelerator_tensor(weight: torch.Tensor) -> bool:
    if not torch.accelerator.is_available():
        return False
    accel = torch.accelerator.current_accelerator()
    return accel is not None and weight.device.type == accel.type


def _digest(weight: torch.Tensor) -> str:
    weight = weight.detach()
    if not _is_accelerator_tensor(weight) or not weight.is_contiguous():
        data = weight.cpu().contiguous().view(-1).view(torch.uint8).numpy()
        return hashlib.sha256(data).hexdigest()
    # Stream the bytes through two pinned buffers: copy chunk i+1 while hashing i.
    if (
        getattr(_local, "device", None) != weight.device
        or _local.bufs[0].numel() < _CHUNK_BYTES
    ):
        _local.device = weight.device
        _local.stream = torch.Stream(device=weight.device)
        _local.events = [torch.Event(device=weight.device) for _ in range(2)]
        _local.bufs = [
            torch.empty(_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
    data = weight.view(-1).view(torch.uint8)
    chunks = [data[i : i + _CHUNK_BYTES] for i in range(0, data.numel(), _CHUNK_BYTES)]

    def copy(i: int) -> None:
        with _local.stream:
            _local.bufs[i % 2][: chunks[i].numel()].copy_(chunks[i], non_blocking=True)
            _local.events[i % 2].record(_local.stream)

    digest = hashlib.sha256()
    for i, chunk in enumerate(chunks):
        if i == 0:
            copy(0)
        if i + 1 < len(chunks):
            copy(i + 1)
        _local.events[i % 2].synchronize()
        digest.update(_local.bufs[i % 2][: chunk.numel()].numpy())
    return digest.hexdigest()


def compute_tensor_digests(model: nn.Module) -> dict[str, str]:
    # Same per-tensor sha256 as hashing each tensor's bytes serially; copies and
    # hashlib release the GIL, so tensors are hashed in parallel threads.
    weights = dict(_weights(model))
    if any(_is_accelerator_tensor(w) for w in weights.values()):
        torch.accelerator.synchronize()  # the copies run on side streams
    with ThreadPoolExecutor(max_workers=_NUM_THREADS) as pool:
        return dict(zip(weights, pool.map(_digest, weights.values())))


def zero_weights(model: nn.Module) -> None:
    for _, weight in _weights(model):
        weight.data.zero_()
