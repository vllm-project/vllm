# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous-run coalescing on `CopyPlanner`'s group-wide CPU address columns."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from vllm.v1.kv_offload.base import CanonicalKVCacheRef

CopyOutputs = tuple[np.ndarray, np.ndarray, np.ndarray]  # (dev, cpu, sizes)
CoalescedRuns = tuple[slice | np.ndarray, np.ndarray | int]


class DirectGroupLayout(NamedTuple):
    """Precomputed coalescing flags derived from a group's `_cpu_columns`."""

    all_full_page: bool
    all_contiguous_rows: bool
    can_coalesce_any: bool
    uniform_stride: int | None
    uniform_page_size: int | None
    full_page_mask: np.ndarray  # (num_refs,) bool
    contiguous_row_mask: np.ndarray  # (num_refs,) bool


def build_direct_group_layout(
    cpu_columns: np.ndarray,
    layer_refs: Sequence[CanonicalKVCacheRef],
    blocks_per_chunk: int,
    *,
    coalesce: bool = True,
) -> DirectGroupLayout:
    _, stride, page_size = cpu_columns
    stride_1d, page_1d = stride[:, 0], page_size[:, 0]
    ref_sizes = np.array([ref.page_size_bytes for ref in layer_refs], dtype=np.uint64)
    full_page = (ref_sizes == page_1d) & (ref_sizes > 0)
    contig_rows = stride_1d == page_1d * np.uint64(blocks_per_chunk)
    has_refs = len(layer_refs) > 0
    all_full = bool(has_refs and full_page.all())
    return DirectGroupLayout(
        all_full_page=all_full,
        all_contiguous_rows=bool(has_refs and contig_rows.all()),
        can_coalesce_any=bool(
            coalesce
            and full_page.any()
            and (blocks_per_chunk > 1 or (full_page & contig_rows).any())
        ),
        uniform_stride=(
            int(stride_1d[0])
            if has_refs and np.all(stride_1d == stride_1d[0])
            else None
        ),
        uniform_page_size=(
            int(ref_sizes[0])
            if all_full and np.all(ref_sizes == ref_sizes[0])
            else None
        ),
        full_page_mask=full_page,
        contiguous_row_mask=contig_rows,
    )


def _cpu_breaks(
    chunk_ids: np.ndarray,
    pages: np.ndarray | None,
    blocks_per_chunk: int,
    contiguous_rows: bool,
) -> np.ndarray:
    if contiguous_rows:
        if pages is None:
            return chunk_ids[1:] != chunk_ids[:-1] + np.uint64(1)
        linear = chunk_ids * np.uint64(blocks_per_chunk) + pages
        return linear[1:] != linear[:-1] + np.uint64(1)
    assert pages is not None
    return pages[1:] == 0


def _fill_cpu_addrs(
    cols: np.ndarray,
    chunk_ids: np.ndarray,
    pages: np.ndarray | None,
    u_stride: int | None,
    u_page: int | None,
    out_2d: np.ndarray,
) -> None:
    base, stride, page_size = cols
    if u_stride is not None and (pages is None or u_page is not None):
        rel = chunk_ids * np.uint64(u_stride)
        if pages is not None:
            assert u_page is not None
            rel = rel + pages * np.uint64(u_page)
        np.add(base, rel[np.newaxis, :], out=out_2d)
    else:
        np.multiply(stride, chunk_ids[np.newaxis, :], out=out_2d)
        out_2d += base
        if pages is not None:
            out_2d += page_size * pages[np.newaxis, :]


def _find_runs(
    dev_ptrs: np.ndarray, page_size: np.ndarray, cpu_breaks: np.ndarray
) -> CoalescedRuns | bool:
    """Return `(starts, run_lengths)`, `False` if nothing merges, or `True`
    if layers disagree on device breaks."""
    num_refs, group_size = dev_ptrs.shape
    if cpu_breaks.all():
        return False
    dev_breaks = dev_ptrs[:, 1:] != dev_ptrs[:, :-1] + page_size
    if cpu_breaks.any():
        dev_breaks |= cpu_breaks
    if num_refs > 1 and not np.all(dev_breaks == dev_breaks[0]):
        return True
    breaks = dev_breaks[0]
    if breaks.all():
        return False
    if not breaks.any():
        return slice(0, 1), group_size
    idx = np.flatnonzero(breaks)
    starts = np.empty(len(idx) + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = idx + 1
    return starts, np.diff(starts, append=group_size)


def _split_and_emit(
    dev_flat: np.ndarray,
    cpu_flat: np.ndarray,
    sizes_flat: np.ndarray,
    pin_bounds: np.ndarray,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    """Write descriptors, splitting only runs that cross `pin_bounds`."""
    out_dev, out_cpu, out_sizes = out

    def copy_range(lo: int, hi: int, dst_idx: int) -> int:
        n = hi - lo
        if n > 0:
            out_dev[dst_idx : dst_idx + n] = dev_flat[lo:hi]
            out_cpu[dst_idx : dst_idx + n] = cpu_flat[lo:hi]
            out_sizes[dst_idx : dst_idx + n] = sizes_flat[lo:hi]
        return dst_idx + n

    i0 = np.searchsorted(pin_bounds, cpu_flat, side="right")
    i1 = np.searchsorted(
        pin_bounds, cpu_flat + sizes_flat.astype(np.uint64) - np.uint64(1), side="right"
    )
    cross = np.flatnonzero(i0 != i1)
    if len(cross) == 0:
        return copy_range(0, len(sizes_flat), op_idx)

    prev = 0
    for j in cross.tolist():
        op_idx = copy_range(prev, j, op_idx)
        d_ptr, c_ptr, rem = int(dev_flat[j]), int(cpu_flat[j]), int(sizes_flat[j])
        for b_idx in range(int(i0[j]), int(i1[j])):
            cut = int(pin_bounds[b_idx])
            seg = cut - c_ptr
            out_dev[op_idx], out_cpu[op_idx], out_sizes[op_idx] = d_ptr, c_ptr, seg
            op_idx += 1
            d_ptr += seg
            c_ptr = cut
            rem -= seg
        out_dev[op_idx], out_cpu[op_idx], out_sizes[op_idx] = d_ptr, c_ptr, rem
        op_idx += 1
        prev = j + 1
    return copy_range(prev, len(sizes_flat), op_idx)


def _emit_slice(
    cols: np.ndarray,
    dev_ptrs: np.ndarray,
    dev_sizes: np.ndarray,
    chunk_ids: np.ndarray,
    pages: np.ndarray | None,
    u_stride: int | None,
    u_page: int | None,
    runs: CoalescedRuns | None,
    pin_bounds: np.ndarray | None,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    out_dev, out_cpu, out_sizes = out
    if runs is None:
        end = op_idx + dev_ptrs.size
        out_dev[op_idx:end] = dev_ptrs.ravel()
        _fill_cpu_addrs(
            cols,
            chunk_ids,
            pages,
            u_stride,
            u_page,
            out_cpu[op_idx:end].reshape(dev_ptrs.shape),
        )
        out_sizes[op_idx:end] = u_page if u_page is not None else dev_sizes
        return end

    starts, run_lengths = runs
    dev_s = dev_ptrs[:, starts]
    c_s, p_s = chunk_ids[starts], (pages[starts] if pages is not None else None)
    p_i64 = cols[2].astype(np.int64)
    sizes_s = (
        p_i64 * run_lengths
        if isinstance(run_lengths, int)
        else p_i64 * run_lengths[np.newaxis, :]
    )
    if pin_bounds is None:
        end = op_idx + dev_s.size
        out_dev[op_idx:end] = dev_s.ravel()
        _fill_cpu_addrs(
            cols, c_s, p_s, u_stride, u_page, out_cpu[op_idx:end].reshape(dev_s.shape)
        )
        out_sizes[op_idx:end] = sizes_s.ravel()
        return end

    cpu_s = np.empty(dev_s.shape, dtype=np.uint64)
    _fill_cpu_addrs(cols, c_s, p_s, u_stride, u_page, cpu_s)
    return _split_and_emit(
        dev_s.ravel(), cpu_s.ravel(), sizes_s.ravel(), pin_bounds, out, op_idx
    )


def fill_direct_group(
    cols: np.ndarray,
    layout: DirectGroupLayout,
    dev_ptrs: np.ndarray,
    dev_sizes: np.ndarray,
    chunk_ids: np.ndarray,
    pages: np.ndarray | None,
    blocks_per_chunk: int,
    pin_bounds: np.ndarray | None,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    """Fill one group's direct descriptors with contiguous-run coalescing."""
    num_refs, group_size = dev_ptrs.shape
    if group_size <= 1 or not layout.can_coalesce_any:
        return _emit_slice(
            cols,
            dev_ptrs,
            dev_sizes,
            chunk_ids,
            pages,
            layout.uniform_stride,
            layout.uniform_page_size,
            None,
            None,
            out,
            op_idx,
        )

    if layout.all_full_page and (
        layout.all_contiguous_rows
        or (blocks_per_chunk > 1 and not layout.contiguous_row_mask.any())
    ):
        found = _find_runs(
            dev_ptrs,
            cols[2],
            _cpu_breaks(chunk_ids, pages, blocks_per_chunk, layout.all_contiguous_rows),
        )
        if found is not True:
            return _emit_slice(
                cols,
                dev_ptrs,
                dev_sizes,
                chunk_ids,
                pages,
                layout.uniform_stride,
                layout.uniform_page_size,
                None if found is False else found,
                pin_bounds,
                out,
                op_idx,
            )

    cpu_breaks_cache: dict[bool, np.ndarray] = {}
    for d in range(num_refs):
        cols_d = cols[:, d : d + 1, :]
        dev_d = dev_ptrs[d : d + 1]
        sizes_d = dev_sizes[d * group_size : (d + 1) * group_size]
        is_full = bool(layout.full_page_mask[d])
        is_contig = bool(layout.contiguous_row_mask[d])
        runs: CoalescedRuns | None = None
        if is_full and (is_contig or blocks_per_chunk > 1):
            if is_contig not in cpu_breaks_cache:
                cpu_breaks_cache[is_contig] = _cpu_breaks(
                    chunk_ids, pages, blocks_per_chunk, is_contig
                )
            found = _find_runs(dev_d, cols_d[2], cpu_breaks_cache[is_contig])
            assert found is not True
            runs = None if found is False else found
        op_idx = _emit_slice(
            cols_d,
            dev_d,
            sizes_d,
            chunk_ids,
            pages,
            int(cols_d[1, 0, 0]),
            int(cols_d[2, 0, 0]) if is_full else None,
            runs,
            pin_bounds,
            out,
            op_idx,
        )
    return op_idx
