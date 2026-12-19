# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-parameter weight digests and reset for verifying weight updates."""

import hashlib
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_comparator import (
    ComparableWeight,
    build_check_entries,
    build_quantized_plan,
)
from vllm.model_executor.parameter import SharedWeightParameter
from vllm.utils.platform_utils import is_pin_memory_available

logger = init_logger(__name__)

_NUM_THREADS = 16
_CHUNK_BYTES = 16 << 20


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


def _digest_sync(weight: torch.Tensor) -> str:
    data = weight.cpu().contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(data).hexdigest()


def _digest_raw_weights(weights: Mapping[str, torch.Tensor]) -> dict[str, str]:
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
        data = weight.view(-1).view(torch.uint8)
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


def _digest_canonical_comparable(comparable: ComparableWeight) -> str:
    h = hashlib.sha256()
    for chunk in comparable.iter_canonical_chunks(comparable.device):
        data = chunk.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
        h.update(data)
    return h.hexdigest()


def compute_tensor_digests(
    model: nn.Module, *, canonical: bool = False
) -> dict[str, str]:
    """Return per-parameter SHA-256 digests.

    When `canonical=True`, supported low-precision weights (such as block-FP8
    with FP32, E8M0, or packed DeepGEMM UE8M0 scales) are streamed through
    their canonical dequantized BF16 representation so mathematically equivalent
    encodings produce identical digests; unsupported packed formats raise
    `NotImplementedError` rather than silently hashing raw bytes.
    """
    # Same per-tensor sha256 as hashing each tensor's bytes serially; copies and
    # hashlib release the GIL, so tensors are hashed in parallel threads.
    weights = dict(_weights(model))
    if not weights:
        return {}
    if not canonical:
        return _digest_raw_weights(weights)

    quantized_plan = build_quantized_plan(model)
    if not quantized_plan:
        return _digest_raw_weights(weights)

    active_plan = {
        name: qw
        for name, qw in quantized_plan.items()
        if name in weights and qw.scale_name in weights
    }
    scale_names = {qw.scale_name for qw in active_plan.values()}
    raw_weights = {
        name: tensor
        for name, tensor in weights.items()
        if name not in active_plan and name not in scale_names
    }
    raw_digests = _digest_raw_weights(raw_weights)

    digests: dict[str, str] = {}
    for entry in build_check_entries(weights, active_plan):
        if entry.name in raw_digests:
            digests[entry.name] = raw_digests[entry.name]
        else:
            digests[entry.name] = _digest_canonical_comparable(entry.comparable)
    return digests


def zero_weights(model: nn.Module) -> None:
    for _, weight in _weights(model):
        weight.data.zero_()
