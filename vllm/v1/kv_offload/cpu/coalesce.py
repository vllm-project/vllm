# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous-run coalescing for direct-layout CPU offload copy planning.

When host KV tensors use layer-major layout (or when `blocks_per_chunk > 1`),
consecutive blocks that are contiguous on both device and host collapse into a
single copy descriptor. Runs that cross interior `cudaHostRegister` chunk
boundaries are split so no descriptor straddles two host registrations.
"""

from collections.abc import Sequence
from typing import NamedTuple, Protocol

import numpy as np

from vllm.v1.kv_offload.base import CanonicalKVCacheRef, DevicePointers


class _RowLayout(Protocol):
    @property
    def base(self) -> int: ...
    @property
    def stride(self) -> int: ...
    @property
    def size(self) -> int: ...


class UniformDirectGroup(NamedTuple):
    """Precomputed metadata for a direct-layout group whose refs all share the
    same page size, CPU row size (== blocks_per_chunk * page_size), and CPU
    row stride, allowing vectorized 2D planning across all layers at once."""

    page_size: int
    cpu_stride: int
    is_contiguous_rows: bool
    cpu_bases: np.ndarray  # shape (num_refs,), uint64


class DirectOutputBuffers(NamedTuple):
    """Destination slices of a `CopyBatch` oriented as (device, CPU, sizes)."""

    dev: np.ndarray
    cpu: np.ndarray
    sizes: np.ndarray


def build_uniform_group(
    layer_refs: Sequence[CanonicalKVCacheRef],
    cpu_rows: Sequence[_RowLayout],
    blocks_per_chunk: int,
) -> UniformDirectGroup | None:
    """Return a `UniformDirectGroup` if every ref in `layer_refs` shares the
    same page size, CPU row size (`blocks_per_chunk * page_size`), and CPU
    stride; otherwise None."""
    if not layer_refs:
        return None
    page_size = layer_refs[0].page_size_bytes
    expected_size = blocks_per_chunk * page_size
    first_row = cpu_rows[layer_refs[0].tensor_idx]
    if page_size <= 0 or first_row.size != expected_size:
        return None
    cpu_stride = first_row.stride
    if any(
        ref.page_size_bytes != page_size
        or cpu_rows[ref.tensor_idx].size != expected_size
        or cpu_rows[ref.tensor_idx].stride != cpu_stride
        for ref in layer_refs[1:]
    ):
        return None
    bases = np.fromiter(
        (cpu_rows[ref.tensor_idx].base for ref in layer_refs),
        dtype=np.uint64,
        count=len(layer_refs),
    )
    return UniformDirectGroup(
        page_size=page_size,
        cpu_stride=cpu_stride,
        is_contiguous_rows=(cpu_stride == expected_size),
        cpu_bases=bases,
    )


def _sub_block_coords(
    cpu_skip_count: int, group_size: int, blocks_per_chunk: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(chunk_indices, sub_block_indices)` when `blocks_per_chunk > 1`."""
    if blocks_per_chunk == 1:
        return None
    flat_k = np.arange(cpu_skip_count, cpu_skip_count + group_size, dtype=np.uint64)
    bpc = np.uint64(blocks_per_chunk)
    return flat_k // bpc, flat_k % bpc


def _cpu_contiguity_breaks(
    cpu_ids_u64: np.ndarray,
    group_size: int,
    blocks_per_chunk: int,
    is_contiguous_rows: bool,
    coords: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Boolean mask of length `group_size - 1`: True where adjacent CPU
    sub-blocks are not contiguous in host memory."""
    if is_contiguous_rows:
        if coords is None:
            ids = cpu_ids_u64[:group_size]
            return ids[1:] != ids[:-1] + np.uint64(1)
        flat_q, flat_s = coords
        linear = cpu_ids_u64[flat_q] * np.uint64(blocks_per_chunk) + flat_s
        return linear[1:] != linear[:-1] + np.uint64(1)
    assert coords is not None
    return coords[1][1:] == 0


def _relative_cpu_offsets(
    cpu_ids_u64: np.ndarray,
    indices: np.ndarray | slice,
    stride: int,
    page_size: int,
    coords: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Byte offsets relative to a CPU tensor's base pointer for `indices`."""
    stride_u64 = np.uint64(stride)
    if coords is None:
        return cpu_ids_u64[indices] * stride_u64
    flat_q, flat_s = coords
    return cpu_ids_u64[flat_q[indices]] * stride_u64 + flat_s[indices] * np.uint64(
        page_size
    )


def _emit_2d_runs(
    dev_starts_2d: np.ndarray,
    cpu_bases: np.ndarray,
    rel_starts_1d: np.ndarray,
    run_sizes_1d: np.ndarray,
    pin_bounds: np.ndarray | None,
    out: DirectOutputBuffers,
    op_idx: int,
) -> int:
    """Write `(num_layers, num_runs)` coalesced descriptors into `out`,
    splitting any run that crosses an interior host-registration boundary."""
    num_layers, num_runs = dev_starts_2d.shape
    end_idx = op_idx + num_layers * num_runs
    if pin_bounds is None:
        out.dev[op_idx:end_idx].reshape(num_layers, num_runs)[:] = dev_starts_2d
        np.add(
            cpu_bases[:, np.newaxis],
            rel_starts_1d[np.newaxis, :],
            out=out.cpu[op_idx:end_idx].reshape(num_layers, num_runs),
        )
        out.sizes[op_idx:end_idx].reshape(num_layers, num_runs)[:] = run_sizes_1d
        return end_idx

    dev_flat = dev_starts_2d.ravel()
    cpu_flat = (cpu_bases[:, np.newaxis] + rel_starts_1d[np.newaxis, :]).ravel()
    sizes_flat = np.broadcast_to(run_sizes_1d, (num_layers, num_runs)).ravel()
    i0 = np.searchsorted(pin_bounds, cpu_flat, side="right")
    i1 = np.searchsorted(
        pin_bounds,
        cpu_flat + sizes_flat.astype(np.uint64) - np.uint64(1),
        side="right",
    )
    cross_indices = np.flatnonzero(i0 != i1)
    if len(cross_indices) == 0:
        out.dev[op_idx:end_idx] = dev_flat
        out.cpu[op_idx:end_idx] = cpu_flat
        out.sizes[op_idx:end_idx] = sizes_flat
        return end_idx

    prev = 0
    for j in cross_indices.tolist():
        if j > prev:
            n = j - prev
            out.dev[op_idx : op_idx + n] = dev_flat[prev:j]
            out.cpu[op_idx : op_idx + n] = cpu_flat[prev:j]
            out.sizes[op_idx : op_idx + n] = sizes_flat[prev:j]
            op_idx += n
        d_ptr, c_ptr, rem = int(dev_flat[j]), int(cpu_flat[j]), int(sizes_flat[j])
        for b_idx in range(int(i0[j]), int(i1[j])):
            cut = int(pin_bounds[b_idx])
            seg = cut - c_ptr
            out.dev[op_idx] = d_ptr
            out.cpu[op_idx] = c_ptr
            out.sizes[op_idx] = seg
            op_idx += 1
            d_ptr += seg
            c_ptr = cut
            rem -= seg
        out.dev[op_idx] = d_ptr
        out.cpu[op_idx] = c_ptr
        out.sizes[op_idx] = rem
        op_idx += 1
        prev = j + 1

    tail = len(sizes_flat) - prev
    if tail > 0:
        out.dev[op_idx : op_idx + tail] = dev_flat[prev:]
        out.cpu[op_idx : op_idx + tail] = cpu_flat[prev:]
        out.sizes[op_idx : op_idx + tail] = sizes_flat[prev:]
        op_idx += tail
    return op_idx


def _fill_uniform_slice(
    group: UniformDirectGroup,
    dev_2d: np.ndarray,
    cpu_ids_u64: np.ndarray,
    blocks_per_chunk: int,
    cpu_skip_count: int,
    pin_bounds: np.ndarray | None,
    out: DirectOutputBuffers,
    op_idx: int,
    *,
    coords: tuple[np.ndarray, np.ndarray] | None = None,
    cpu_breaks: np.ndarray | None = None,
) -> int | None:
    """Fill direct descriptors for `num_layers >= 1` homogeneous refs.

    Returns the updated `op_idx`, or None when `num_layers > 1` and layers
    disagree on device contiguity breaks (triggering per-ref fallback)."""
    num_layers, group_size = dev_2d.shape
    page_size = group.page_size
    if coords is None and blocks_per_chunk > 1:
        coords = _sub_block_coords(cpu_skip_count, group_size, blocks_per_chunk)

    if group_size > 1 and (group.is_contiguous_rows or blocks_per_chunk > 1):
        if cpu_breaks is None:
            cpu_breaks = _cpu_contiguity_breaks(
                cpu_ids_u64,
                group_size,
                blocks_per_chunk,
                group.is_contiguous_rows,
                coords,
            )
        page_u64 = np.uint64(page_size)
        breaks: np.ndarray | None = None
        if not cpu_breaks.any():
            dev_breaks = dev_2d[:, 1:] != dev_2d[:, :-1] + page_u64
            if num_layers > 1 and not np.all(dev_breaks == dev_breaks[0]):
                return None
            breaks = dev_breaks[0]
        elif not cpu_breaks.all():
            cpu_keep = np.flatnonzero(~cpu_breaks)
            dev_breaks = dev_2d[:, cpu_keep + 1] != dev_2d[:, cpu_keep] + page_u64
            if num_layers > 1 and not np.all(dev_breaks == dev_breaks[0]):
                return None
            if not dev_breaks[0].all():
                breaks = np.ones(group_size - 1, dtype=bool)
                breaks[cpu_keep] = dev_breaks[0]

        if breaks is not None and not breaks.all():
            if not breaks.any():
                dev_starts_2d = dev_2d[:, :1]
                rel_starts = _relative_cpu_offsets(
                    cpu_ids_u64, slice(0, 1), group.cpu_stride, page_size, coords
                )
                run_sizes = np.array([group_size * page_size], dtype=np.int64)
            else:
                break_idx = np.flatnonzero(breaks)
                starts = np.empty(len(break_idx) + 1, dtype=np.intp)
                starts[0] = 0
                starts[1:] = break_idx + 1
                dev_starts_2d = dev_2d[:, starts]
                rel_starts = _relative_cpu_offsets(
                    cpu_ids_u64, starts, group.cpu_stride, page_size, coords
                )
                run_sizes = np.diff(starts, append=group_size) * page_size
            return _emit_2d_runs(
                dev_starts_2d,
                group.cpu_bases,
                rel_starts,
                run_sizes,
                pin_bounds,
                out,
                op_idx,
            )

    # Uncoalesced vectorized fill across all `num_layers` layers at once.
    end_idx = op_idx + num_layers * group_size
    out.dev[op_idx:end_idx] = dev_2d.ravel()
    rel_all = _relative_cpu_offsets(
        cpu_ids_u64, slice(None, group_size), group.cpu_stride, page_size, coords
    )
    np.add(
        group.cpu_bases[:, np.newaxis],
        rel_all[np.newaxis, :],
        out=out.cpu[op_idx:end_idx].reshape(num_layers, group_size),
    )
    out.sizes[op_idx:end_idx] = page_size
    return end_idx


def fill_direct_group(
    uniform_group: UniformDirectGroup | None,
    layer_refs: Sequence[CanonicalKVCacheRef],
    cpu_rows: Sequence[_RowLayout],
    device_ptrs: DevicePointers,
    dev_ptr_offset: int,
    cpu_block_ids: np.ndarray,
    blocks_per_chunk: int,
    group_size: int,
    cpu_skip_count: int,
    pin_bounds: np.ndarray | None,
    out: DirectOutputBuffers,
    op_idx: int,
) -> tuple[int, int] | None:
    """Fill one group's direct descriptors with contiguous-run coalescing.

    Returns `(new_op_idx, bytes_added)`, or None for a heterogeneous ref whose
    `cpu_row.size != blocks_per_chunk * page_size` (caller falls back to
    `compute_sub_block_ptrs`)."""
    if group_size == 0:
        return op_idx, 0

    cpu_ids_u64 = cpu_block_ids.astype(np.uint64, copy=False)
    if uniform_group is not None:
        num_layers = len(uniform_group.cpu_bases)
        dev_2d = device_ptrs.ptrs[
            dev_ptr_offset : dev_ptr_offset + num_layers * group_size
        ].reshape(num_layers, group_size)
        new_op_idx = _fill_uniform_slice(
            uniform_group,
            dev_2d,
            cpu_ids_u64,
            blocks_per_chunk,
            cpu_skip_count,
            pin_bounds,
            out,
            op_idx,
        )
        if new_op_idx is not None:
            return new_op_idx, num_layers * group_size * uniform_group.page_size

    # Heterogeneous-ref or heterogeneous-device-break fallback.
    if any(
        ref.page_size_bytes <= 0
        or cpu_rows[ref.tensor_idx].size != blocks_per_chunk * ref.page_size_bytes
        for ref in layer_refs
    ):
        return None

    coords = _sub_block_coords(cpu_skip_count, group_size, blocks_per_chunk)
    cpu_breaks_cache: dict[bool, np.ndarray] = {}
    num_bytes = 0
    for d, data_ref in enumerate(layer_refs):
        page_size = data_ref.page_size_bytes
        cpu_row = cpu_rows[data_ref.tensor_idx]
        ptr_start = dev_ptr_offset + d * group_size
        dev_ptrs = device_ptrs.ptrs[ptr_start : ptr_start + group_size]
        is_contig = cpu_row.stride == cpu_row.size
        c_breaks: np.ndarray | None = None
        if group_size > 1 and (is_contig or blocks_per_chunk > 1):
            if is_contig not in cpu_breaks_cache:
                cpu_breaks_cache[is_contig] = _cpu_contiguity_breaks(
                    cpu_ids_u64, group_size, blocks_per_chunk, is_contig, coords
                )
            c_breaks = cpu_breaks_cache[is_contig]
        single_group = UniformDirectGroup(
            page_size=page_size,
            cpu_stride=cpu_row.stride,
            is_contiguous_rows=is_contig,
            cpu_bases=np.array([cpu_row.base], dtype=np.uint64),
        )
        new_op_idx = _fill_uniform_slice(
            single_group,
            dev_ptrs[np.newaxis, :],
            cpu_ids_u64,
            blocks_per_chunk,
            cpu_skip_count,
            pin_bounds,
            out,
            op_idx,
            coords=coords,
            cpu_breaks=c_breaks,
        )
        assert new_op_idx is not None
        op_idx = new_op_idx
        num_bytes += group_size * page_size
    return op_idx, num_bytes
