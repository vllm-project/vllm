# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-parameter weight digests, snapshots, and reset for verifying weight updates."""

import contextlib
import hashlib
import math
import mmap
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
    compare_weights,
)
from vllm.model_executor.parameter import SharedWeightParameter
from vllm.utils.platform_utils import is_pin_memory_available

logger = init_logger(__name__)

_NUM_THREADS = 16
_CHUNK_BYTES = 16 << 20
_SNAPSHOT_ALIGN = 64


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


def _json_float(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _padded(nbytes: int, align: int = _SNAPSHOT_ALIGN) -> int:
    return (nbytes + align - 1) // align * align


class WeightSnapshot:
    """Host mmap-backed snapshot for quantization-aware numeric comparison.

    Copies all parameters into one 64-byte-aligned anonymous mmap arena so the
    entire snapshot is released cleanly via one `munmap` once comparison passes
    or `clear()` is called.
    """

    def __init__(self) -> None:
        self._mmap: mmap.mmap | None = None
        self._arena: torch.Tensor | None = None
        self._tensors: dict[str, torch.Tensor] | None = None

    @property
    def active(self) -> bool:
        return self._tensors is not None

    def clear(self) -> None:
        mm = self._mmap
        self._tensors = None
        self._arena = None
        self._mmap = None
        if mm is not None:
            mm.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.clear()

    def capture(self, model: nn.Module) -> None:
        """Capture all model parameters into a fresh host mmap arena."""
        named_tensors = [(name, t.detach()) for name, t in _weights(model)]
        if len({name for name, _ in named_tensors}) != len(named_tensors):
            raise ValueError("Duplicate parameter names encountered during snapshot")

        total_bytes = max(
            sum(_padded(t.nbytes) for _, t in named_tensors), _SNAPSHOT_ALIGN
        )
        new_mmap = mmap.mmap(-1, total_bytes)
        new_arena: torch.Tensor | None = None
        new_tensors: dict[str, torch.Tensor] = {}
        try:
            new_arena = torch.frombuffer(new_mmap, dtype=torch.uint8)
            offset = 0
            for name, tensor in named_tensors:
                nbytes = tensor.nbytes
                if nbytes == 0:
                    view = torch.empty(tensor.shape, dtype=tensor.dtype)
                else:
                    raw_view = new_arena[offset : offset + nbytes]
                    view = raw_view.view(tensor.dtype).view(tensor.shape)
                    view.copy_(tensor)
                    offset += _padded(nbytes)
                new_tensors[name] = view
        except BaseException:
            new_tensors.clear()
            new_arena = None
            new_mmap.close()
            raise

        # Publish atomically only after every copy succeeded.
        self.clear()
        self._mmap = new_mmap
        self._arena = new_arena
        self._tensors = new_tensors

    def compare(
        self, model: nn.Module, *, allow_quant_error: bool = False
    ) -> dict[str, dict[str, float | int | None]]:
        """Compare `model` against the captured snapshot.

        Returns a mapping of mismatched parameter names to error diagnostics
        (`max_abs_err`, `mean_abs_err`, `num_exceed`). Non-finite errors are
        encoded as `None` for strict JSON compatibility. Automatically releases
        the snapshot arena when comparison succeeds with no mismatches.
        """
        if self._tensors is None:
            raise RuntimeError("No weight snapshot captured; call action='snapshot'")

        quantized_plan = build_quantized_plan(model)
        actual_weights = dict(_weights(model))
        expect_entries = list(build_check_entries(self._tensors, quantized_plan))
        actual_entries = list(build_check_entries(actual_weights, quantized_plan))

        mismatches: dict[str, dict[str, float | int | None]] = {}
        if [e.name for e in expect_entries] != [a.name for a in actual_entries]:
            expect_names = {e.name for e in expect_entries}
            actual_names = {a.name for a in actual_entries}
            for missing in sorted(expect_names ^ actual_names):
                mismatches[missing] = {
                    "max_abs_err": None,
                    "mean_abs_err": None,
                    "num_exceed": -1,
                }
            return mismatches

        for expect_entry, actual_entry in zip(
            expect_entries, actual_entries, strict=True
        ):
            res = compare_weights(expect_entry.comparable, actual_entry.comparable)
            if res.equal or (allow_quant_error and res.num_exceed == 0):
                continue
            mismatches[expect_entry.name] = {
                "max_abs_err": _json_float(res.max_abs_err),
                "mean_abs_err": _json_float(res.mean_abs_err),
                "num_exceed": res.num_exceed,
            }

        if not mismatches:
            self.clear()
        return mismatches
