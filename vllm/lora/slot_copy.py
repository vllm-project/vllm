# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Batched strided copies into resident LoRA buffers."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch

from vllm.triton_utils import tl, triton

_DTYPES = {torch.float16: (0, 2), torch.bfloat16: (1, 2), torch.float32: (2, 4)}
_BLOCK_SIZE = 4096
_MAX_DIMS = 4


@triton.jit(do_not_specialize=["n_copies"])
def _copy_slots(metadata, n_copies, BLOCK_SIZE: tl.constexpr, MAX_DIMS: tl.constexpr):
    row_size: tl.constexpr = 6 + 3 * MAX_DIMS
    work = metadata + n_copies * row_size + tl.program_id(0) * 2
    tensor_index = tl.load(work)
    first_element = tl.load(work + 1)
    row = metadata + tensor_index * row_size
    source = tl.load(row)
    destination = tl.load(row + 1)
    count = tl.load(row + 2)
    source_dtype = tl.load(row + 3)
    destination_dtype = tl.load(row + 4)
    axis = tl.load(row + 5).to(tl.int32) - 1
    elements = first_element + tl.arange(0, BLOCK_SIZE)
    mask = elements < count
    remaining = elements
    source_offsets = tl.full((BLOCK_SIZE,), 0, tl.int64)
    destination_offsets = tl.full((BLOCK_SIZE,), 0, tl.int64)
    while axis > 0:
        size = tl.load(row + 6 + axis)
        coordinate = remaining % size
        remaining = remaining // size
        source_offsets += coordinate * tl.load(row + 6 + MAX_DIMS + axis)
        destination_offsets += coordinate * tl.load(row + 6 + 2 * MAX_DIMS + axis)
        axis -= 1
    source_offsets += remaining * tl.load(row + 6 + MAX_DIMS)
    destination_offsets += remaining * tl.load(row + 6 + 2 * MAX_DIMS)

    if source_dtype == destination_dtype:
        # Same-dtype copies preserve every bit, including signaling NaNs.
        if source_dtype == 2:
            bits32 = tl.load(
                source.to(tl.pointer_type(tl.uint32)) + source_offsets, mask, other=0
            )
            tl.store(
                destination.to(tl.pointer_type(tl.uint32)) + destination_offsets,
                bits32,
                mask,
            )
        else:
            bits16 = tl.load(
                source.to(tl.pointer_type(tl.uint16)) + source_offsets, mask, other=0
            )
            tl.store(
                destination.to(tl.pointer_type(tl.uint16)) + destination_offsets,
                bits16,
                mask,
            )
    else:
        if source_dtype == 0:
            values = tl.load(
                source.to(tl.pointer_type(tl.float16)) + source_offsets, mask, other=0
            ).to(tl.float32)
        elif source_dtype == 1:
            values = tl.load(
                source.to(tl.pointer_type(tl.bfloat16)) + source_offsets, mask, other=0
            ).to(tl.float32)
        else:
            values = tl.load(
                source.to(tl.pointer_type(tl.float32)) + source_offsets, mask, other=0
            )
        if destination_dtype == 0:
            tl.store(
                destination.to(tl.pointer_type(tl.float16)) + destination_offsets,
                values.to(tl.float16),
                mask,
            )
        elif destination_dtype == 1:
            tl.store(
                destination.to(tl.pointer_type(tl.bfloat16)) + destination_offsets,
                values.to(tl.bfloat16),
                mask,
            )
        else:
            tl.store(
                destination.to(tl.pointer_type(tl.float32)) + destination_offsets,
                values,
                mask,
            )


@dataclass(slots=True)
class _TensorMetadata:
    tensor: torch.Tensor
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: int
    count: int
    start: int
    end: int


def _describe_tensor(
    tensor: torch.Tensor, device: torch.device, *, destination: bool
) -> _TensorMetadata:
    if tensor.device != device:
        raise ValueError("LoRA slot copies require tensors on the same CUDA device")
    shape = tuple(tensor.shape)
    if tensor.layout != torch.strided or not 1 <= len(shape) <= 4:
        raise ValueError(
            "LoRA slot copies require strided tensors with 1 to 4 dimensions"
        )
    dtype_info = _DTYPES.get(tensor.dtype)
    if dtype_info is None:
        raise ValueError("LoRA slot copies support float16, bfloat16 and float32")
    if tensor.is_neg():
        raise ValueError("LoRA slot copies do not support negative views")
    strides = tensor.stride()
    if any(stride < 0 for stride in strides):
        raise ValueError("LoRA slot copies require nonnegative strides")
    count = tensor.numel()
    if destination and count:
        # Covers contiguous, permuted, padded and stepped LoRA factor views.
        # Reject layouts whose elements may overlap, including expanded writes.
        span = 1
        for stride, size in sorted(
            (stride, size) for size, stride in zip(shape, strides) if size > 1
        ):
            if stride < span:
                raise ValueError("LoRA slot destination may have overlapping elements")
            span += (size - 1) * stride
    start = tensor.data_ptr()
    size = 1 + sum((n - 1) * stride for n, stride in zip(shape, strides))
    dtype, item_size = dtype_info
    return _TensorMetadata(
        tensor,
        shape,
        strides,
        dtype,
        count,
        start,
        start + size * item_size,
    )


def _validate_disjoint(
    destinations: Sequence[_TensorMetadata], sources: Sequence[_TensorMetadata]
) -> None:
    writes = sorted(destinations, key=lambda item: item.start)
    for index, destination in enumerate(writes):
        for other_index in range(index + 1, len(writes)):
            other = writes[other_index]
            if other.start >= destination.end:
                break
            if not _disjoint_columns(destination, other):
                raise ValueError(
                    "LoRA slot destinations have overlapping address spans"
                )
    # Read-only sources may overlap each other. Intersecting bounding spans
    # are permitted only for provably disjoint columns of the same row layout.
    index = 0
    for source in sorted(sources, key=lambda item: item.start):
        while index < len(writes) and writes[index].end <= source.start:
            index += 1
        for write_index in range(index, len(writes)):
            destination = writes[write_index]
            if destination.start >= source.end:
                break
            if destination.end > source.start and not _disjoint_columns(
                source, destination
            ):
                raise ValueError(
                    "LoRA slot sources and destinations have overlapping address spans"
                )


def _disjoint_columns(first: _TensorMetadata, second: _TensorMetadata) -> bool:
    if (
        len(first.shape) != 2
        or len(second.shape) != 2
        or first.dtype != second.dtype
        or first.strides[1] != 1
        or second.strides[1] != 1
        or first.strides[0] != second.strides[0]
        or first.strides[0] <= 0
        or first.tensor.untyped_storage().data_ptr()
        != second.tensor.untyped_storage().data_ptr()
    ):
        return False
    row_stride = first.strides[0]
    first_start = first.tensor.storage_offset() % row_stride
    second_start = second.tensor.storage_offset() % row_stride
    first_end = first_start + first.shape[1]
    second_end = second_start + second.shape[1]
    return bool(
        first_end <= row_stride
        and second_end <= row_stride
        and (first_end <= second_start or second_end <= first_start)
    )


def _prepare_copy(
    destinations: Sequence[torch.Tensor], sources: Sequence[torch.Tensor]
) -> tuple[torch.device | None, list[int], int, int]:
    if len(destinations) != len(sources):
        raise ValueError(
            "LoRA slot copies need the same number of sources and destinations"
        )
    if not destinations:
        return None, [], 0, 0
    device = destinations[0].device
    if device.type != "cuda":
        raise ValueError("LoRA slot copies require tensors on one CUDA device")
    pairs = []
    for destination, source in zip(destinations, sources):
        target = _describe_tensor(destination, device, destination=True)
        origin = _describe_tensor(source, device, destination=False)
        if target.shape != origin.shape:
            raise ValueError("LoRA slot source and destination shapes must match")
        if target.count:
            pairs.append((target, origin))
    _validate_disjoint([d for d, _ in pairs], [s for _, s in pairs])
    blocks = sum(triton.cdiv(d.count, _BLOCK_SIZE) for d, _ in pairs)
    if blocks > 2**31 - 1:
        raise ValueError("LoRA slot copy exceeds the maximum GPU grid size")
    descriptors = []
    work: list[int] = []
    for index, (target, origin) in enumerate(pairs):
        padding = _MAX_DIMS - len(target.shape)
        descriptors.extend(
            [
                origin.start,
                target.start,
                target.count,
                origin.dtype,
                target.dtype,
                len(target.shape),
                *(list(target.shape) + [1] * padding),
                *(list(origin.strides) + [0] * padding),
                *(list(target.strides) + [0] * padding),
            ]
        )
        for first_element in range(0, target.count, _BLOCK_SIZE):
            work.extend((index, first_element))
    return device, descriptors + work, blocks, len(pairs)


def _upload_metadata(rows: list[int], device: torch.device) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Construct LoRASlotCopyPlan before CUDA graph capture")
    host_metadata = torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True)
    return host_metadata.to(device, non_blocking=True)


class LoRASlotCopyPlan:
    """Reuse one descriptor table for fixed source and destination views.

    Construct outside CUDA graph capture. Tensor values may change in place;
    their storage, shape, strides and dtype must remain fixed for the lifetime
    of the plan. The plan retains the tensors and submits copies on the current
    CUDA stream. Callers order producers and consumers across streams.

    Destination elements must not overlap. Source/destination address spans
    must be disjoint, except for disjoint columns of a shared two-dimensional
    row layout. Other interleaved views and self-copies are rejected. This is
    an inference operation and does not record autograd history. A captured
    graph must retain its plan. Construct on the capture stream before capture,
    or call ``copy()`` on that stream before capture to establish dependencies.
    Construction compiles and binds the kernel without writing tensor values.
    """

    def __init__(
        self, destinations: Sequence[torch.Tensor], sources: Sequence[torch.Tensor]
    ) -> None:
        self._destinations = tuple(destinations)
        self._sources = tuple(sources)
        device, rows, self._blocks, self._copies = _prepare_copy(
            self._destinations, self._sources
        )
        if not rows:
            return
        assert device is not None
        self._device = device
        assert device.index is not None
        self._device_index = device.index
        with torch.accelerator.device_index(device.index):
            stream = torch.cuda.current_stream(device)
            self._metadata = _upload_metadata(rows, device)
            self._ready = torch.cuda.Event()
            self._ready.record(stream)
            self._streams = {stream.cuda_stream}
            for tensor in (*self._destinations, *self._sources):
                tensor.record_stream(stream)
            compiled = _copy_slots.warmup(
                self._metadata,
                n_copies=self._copies,
                BLOCK_SIZE=_BLOCK_SIZE,
                MAX_DIMS=_MAX_DIMS,
                grid=(self._blocks,),
            )
            # Binding loads the binary but never launches it against slot data.
            self._launcher = partial(
                compiled[(self._blocks, 1, 1)],
                self._metadata,
                self._copies,
                _BLOCK_SIZE,
                _MAX_DIMS,
            )

    def copy(self) -> None:
        """Copy every selected factor in one kernel, preserving all other bytes."""
        if not self._blocks:
            return
        if torch.accelerator.current_device_index() == self._device_index:
            stream_id = torch._C._cuda_getCurrentRawStream(self._device_index)
            if stream_id in self._streams:
                # The bound launch is also safe inside an external capture.
                self._launcher(stream=stream_id)
                return
        with torch.accelerator.device_index(self._device_index):
            stream = torch.cuda.current_stream(self._device)
            if stream.cuda_stream not in self._streams:
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError(
                        "Call LoRASlotCopyPlan.copy on the capture stream "
                        "before capture"
                    )
                stream.wait_event(self._ready)
                for tensor in (self._metadata, *self._destinations, *self._sources):
                    tensor.record_stream(stream)
                self._streams.add(stream.cuda_stream)
            self._launcher(stream=stream.cuda_stream)


def copy_lora_slot_weights(
    destinations: Sequence[torch.Tensor], sources: Sequence[torch.Tensor]
) -> None:
    """Copy same-shaped GPU tensor pairs with one strided Triton launch.

    Supports one to four dimensions and float16, bfloat16 and float32, including
    mixed dtypes. Only selected destination views are written; padding is never
    cleared. CPU tensors and overlapping reads/writes are rejected before any
    writes. For stable views, retain ``LoRASlotCopyPlan`` to reuse descriptors.
    """
    LoRASlotCopyPlan(destinations, sources).copy()
