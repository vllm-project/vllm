# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-tensor weight digests and reset, for verifying weight updates."""

import hashlib
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import torch
import torch.nn as nn
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from vllm.logger import init_logger
from vllm.model_executor.parameter import SharedWeightParameter
from vllm.model_executor.utils import derived_tensors
from vllm.utils.platform_utils import is_pin_memory_available

logger = init_logger(__name__)

_NUM_THREADS = 16
_CHUNK_BYTES = 16 << 20


def _unwrap_tensors(
    name: str, tensor: torch.Tensor, *, skipped: bool = False
) -> Iterator[tuple[str, torch.Tensor, bool]]:
    # Both keep their bytes in inner tensors (e.g. TorchAO's qdata and scale).
    skipped = skipped or bool(getattr(tensor, "_skip_weight_check", False))
    if isinstance(tensor, SharedWeightParameter):
        for index, partition in tensor.partitions.items():
            yield from _unwrap_tensors(f"{name}.{index}", partition, skipped=skipped)
    elif is_traceable_wrapper_subclass(tensor):
        for attr in tensor.__tensor_flatten__()[0]:
            yield from _unwrap_tensors(
                f"{name}.{attr}", getattr(tensor, attr), skipped=skipped
            )
    else:
        yield name, tensor, skipped


def _tensors(name: str, tensor: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    for leaf_name, leaf_tensor, _ in _unwrap_tensors(name, tensor):
        yield leaf_name, leaf_tensor


def _storage_key(tensor: torch.Tensor) -> tuple[torch.device, int] | None:
    if tensor.is_meta:
        return None
    ptr = tensor.untyped_storage().data_ptr()
    return (tensor.device, ptr) if ptr else None


def _iter_model_tensors(
    model: nn.Module,
) -> Iterator[tuple[str, torch.Tensor, bool]]:
    """Yield `(name, tensor, protect)` for parameters, persistent buffers, and
    module-tracked `refill_derived()` tensors."""
    for prefix, module in model.named_modules():
        dot = f"{prefix}." if prefix else ""
        for attr, param in module._parameters.items():
            if param is not None:
                yield f"{dot}{attr}", param, False
        for attr, buf in module._buffers.items():
            if buf is not None and attr not in module._non_persistent_buffers_set:
                yield f"{dot}{attr}", buf, True
        for attr, is_const in derived_tensors(module).items():
            if attr in module._parameters or (
                attr in module._buffers
                and attr not in module._non_persistent_buffers_set
            ):
                continue
            tensor = getattr(module, attr, None)
            if isinstance(tensor, torch.Tensor):
                yield f"{dot}{attr}", tensor, is_const


def _weights(model: nn.Module) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    skipped_storages: set[tuple[torch.device, int]] = set()
    seen_ids: set[int] = set()
    for name, tensor, _ in _iter_model_tensors(model):
        for leaf_name, leaf, skipped in _unwrap_tensors(name, tensor):
            if skipped:
                if (key := _storage_key(leaf)) is not None:
                    skipped_storages.add(key)
            elif id(leaf) not in seen_ids:
                seen_ids.add(id(leaf))
                weights[leaf_name] = leaf
    if skipped_storages:
        weights = {
            name: leaf
            for name, leaf in weights.items()
            if _storage_key(leaf) not in skipped_storages
        }
    return weights


def _digest_sync(weight: torch.Tensor) -> str:
    data = weight.cpu().contiguous().unsqueeze(-1).view(torch.uint8).flatten().numpy()
    return hashlib.sha256(data).hexdigest()


def compute_tensor_digests(model: nn.Module) -> dict[str, str]:
    # Same per-tensor sha256 as hashing each tensor's bytes serially; copies and
    # hashlib release the GIL, so tensors are hashed in parallel threads.
    weights = _weights(model)
    if not weights:
        return {}

    accel_type = (
        accel.type
        if torch.accelerator.is_available()
        and (accel := torch.accelerator.current_accelerator()) is not None
        else None
    )
    accel_devices = {w.device for w in weights.values() if w.device.type == accel_type}
    for dev in accel_devices:
        torch.accelerator.synchronize(dev)  # the copies run on side streams

    use_pinned = bool(accel_devices) and is_pin_memory_available()
    chunk_bytes = min(
        _CHUNK_BYTES,
        max(
            (
                w.nbytes
                for w in weights.values()
                if w.device.type == accel_type and w.is_contiguous()
            ),
            default=0,
        ),
    )
    local = threading.local()

    def digest(weight: torch.Tensor) -> str:
        weight = weight.detach()
        if not weight.numel():
            return hashlib.sha256().hexdigest()
        is_accel = weight.device.type == accel_type
        if is_accel and getattr(local, "device", None) != weight.device:
            torch.accelerator.set_device_index(weight.device)
            local.device = weight.device
            local.stream = None
            local.pinned_ok = use_pinned
        if not is_accel or not local.pinned_ok or not weight.is_contiguous():
            return _digest_sync(weight)
        # Stream bytes through two pinned buffers: copy chunk i+1 while hashing i.
        stream = local.stream
        if stream is None:
            try:
                stream = torch.Stream(device=weight.device)
                events = [torch.Event(device=weight.device) for _ in range(2)]
                bufs = [
                    torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=True)
                    for _ in range(2)
                ]
            except (RuntimeError, NotImplementedError) as exc:
                local.pinned_ok = False
                logger.warning_once(
                    "Falling back to synchronous CPU weight digest copy on %s: %s",
                    weight.device,
                    exc,
                )
                return _digest_sync(weight)
            local.stream = stream
            local.events = events
            local.bufs = bufs
        events = local.events
        bufs = local.bufs
        data = weight.unsqueeze(-1).view(torch.uint8).flatten()
        chunks = [
            data[i : i + chunk_bytes] for i in range(0, data.numel(), chunk_bytes)
        ]

        def copy(i: int) -> None:
            with stream:
                bufs[i % 2][: chunks[i].numel()].copy_(chunks[i], non_blocking=True)
                events[i % 2].record(stream)

        h = hashlib.sha256()
        try:
            for i, chunk in enumerate(chunks):
                if i == 0:
                    copy(0)
                if i + 1 < len(chunks):
                    copy(i + 1)
                events[i % 2].synchronize()
                h.update(bufs[i % 2][: chunk.numel()].numpy())
        except BaseException:
            stream.synchronize()
            raise
        return h.hexdigest()

    with ThreadPoolExecutor(max_workers=min(_NUM_THREADS, len(weights))) as pool:
        return dict(zip(weights, pool.map(digest, weights.values())))


def zero_weights(model: nn.Module) -> None:
    reset_tensors: list[torch.Tensor] = []
    protected: set[tuple[torch.device, int]] = set()
    seen_ids: set[int] = set()
    for name, tensor, protect in _iter_model_tensors(model):
        for _, leaf, skipped in _unwrap_tensors(name, tensor):
            if protect or skipped:
                if (key := _storage_key(leaf)) is not None:
                    protected.add(key)
            elif id(leaf) not in seen_ids:
                seen_ids.add(id(leaf))
                reset_tensors.append(leaf)
    for weight in reset_tensors:
        if _storage_key(weight) not in protected:
            weight.data.zero_()


WeightCheckerModel = Literal["target", "draft", "both"]
