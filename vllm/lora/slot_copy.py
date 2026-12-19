# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Batched strided copies into resident LoRA buffers."""

from array import array
from collections.abc import Sequence
from dataclasses import dataclass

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
    device: torch.device
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: int
    count: int
    start: int
    end: int
    last_write_stream: int | None = None


def _describe_tensor(
    tensor: torch.Tensor, device: torch.device, *, destination: bool
) -> _TensorMetadata:
    if tensor.device != device:
        raise ValueError("LoRA slot copies require tensors on the same CUDA device")
    shape = tensor.shape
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
    if tensor.is_contiguous():
        size = count
    else:
        size = 1 + sum((n - 1) * stride for n, stride in zip(shape, strides))
    dtype, item_size = dtype_info
    return _TensorMetadata(
        tensor,
        device,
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
    destinations: Sequence[torch.Tensor | _TensorMetadata],
    sources: Sequence[torch.Tensor],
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
        target = (
            destination
            if isinstance(destination, _TensorMetadata)
            else _describe_tensor(destination, device, destination=True)
        )
        if target.device != device:
            raise ValueError("LoRA slot copies require tensors on the same CUDA device")
        origin = _describe_tensor(source, device, destination=False)
        if target.shape != origin.shape:
            raise ValueError("LoRA slot source and destination shapes must match")
        if target.count:
            pairs.append((target, origin))
    _validate_disjoint([d for d, _ in pairs], [s for _, s in pairs])
    blocks = sum((d.count + _BLOCK_SIZE - 1) // _BLOCK_SIZE for d, _ in pairs)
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
                *target.shape,
                *((1,) * padding),
                *origin.strides,
                *((0,) * padding),
                *target.strides,
                *((0,) * padding),
            ]
        )
        for first_element in range(0, target.count, _BLOCK_SIZE):
            work.extend((index, first_element))
    descriptors.extend(work)
    return device, descriptors, blocks, len(pairs)


def _upload_metadata(rows: list[int], device: torch.device) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Update LoRA slot weights outside CUDA graph capture")
    # Convert Python integers in bulk before copying to pinned host memory.
    host_metadata = torch.frombuffer(array("q", rows), dtype=torch.int64).pin_memory()
    return host_metadata.to(device, non_blocking=True)


def copy_lora_slot_weights(
    destinations: Sequence[torch.Tensor | _TensorMetadata],
    sources: Sequence[torch.Tensor],
) -> None:
    """Copy same-shaped GPU tensor pairs with one strided Triton launch.

    Supports one to four dimensions and float16, bfloat16 and float32, including
    mixed dtypes. Only selected destination views are written; padding is never
    cleared. CPU tensors and overlapping reads/writes are rejected before any
    writes. Call outside CUDA graph capture.
    """
    device, rows, blocks, copies = _prepare_copy(destinations, sources)
    if not blocks:
        return
    assert device is not None and device.index is not None
    with torch.accelerator.device_index(device.index):
        stream = torch.cuda.current_stream(device)
        metadata = _upload_metadata(rows, device)
        stream_id = stream.cuda_stream
        for destination in destinations:
            if isinstance(destination, _TensorMetadata):
                # The allocator remembers a recorded stream until the allocation
                # is freed. This target view lives for the active slot lifetime.
                if destination.last_write_stream != stream_id:
                    destination.tensor.record_stream(stream)
                    destination.last_write_stream = stream_id
            else:
                destination.record_stream(stream)
        for source in sources:
            source.record_stream(stream)
        _copy_slots[(blocks,)](
            metadata, copies, BLOCK_SIZE=_BLOCK_SIZE, MAX_DIMS=_MAX_DIMS
        )
