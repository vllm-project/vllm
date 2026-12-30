# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous-run coalescing on `CopyPlanner`'s group-wide CPU address columns."""

import numpy as np

CopyOutputs = tuple[np.ndarray, np.ndarray, np.ndarray]  # (dev, cpu, sizes)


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
    ends = cpu_flat + sizes_flat.astype(np.uint64, copy=False)
    cross = np.flatnonzero(ends > pin_bounds[i0])
    if not len(cross):
        return copy_range(0, len(sizes_flat), op_idx)

    # Exclusive ends on a boundary belong to the preceding registration.
    i1 = np.searchsorted(pin_bounds, ends[cross], side="left")
    prev = 0
    for j, stop in zip(cross.tolist(), i1.tolist()):
        op_idx = copy_range(prev, j, op_idx)
        d_ptr, c_ptr, rem = int(dev_flat[j]), int(cpu_flat[j]), int(sizes_flat[j])
        for b_idx in range(int(i0[j]), stop):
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


def fill_direct_group(
    dev_ptrs: np.ndarray,
    cpu_ptrs: np.ndarray,
    sizes: np.ndarray,
    coalesce: bool,
    pin_bounds: np.ndarray | None,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    """Merge adjacent copies only within a row and on both sides of the copy."""
    dev_flat, cpu_flat = dev_ptrs.ravel(), cpu_ptrs.ravel()
    if coalesce and dev_ptrs.shape[1] > 1:
        # Each row copies a fixed number of bytes per block. A gap on either
        # side (including padding in partial pages) starts a new run.
        page = sizes.reshape(dev_ptrs.shape)[:, :1]
        starts = np.empty(dev_ptrs.shape, dtype=np.bool_)
        starts[:, 0] = True
        starts[:, 1:] = (
            (np.diff(dev_ptrs, axis=1) != page)
            | (np.diff(cpu_ptrs, axis=1) != page)
            | (page == 0)
        )
        if not starts.all():
            idx = np.flatnonzero(starts)
            dev_flat, cpu_flat = dev_flat[idx], cpu_flat[idx]
            lengths = np.diff(idx, append=sizes.size)
            sizes = sizes[idx] * lengths.astype(np.uint64)
            if pin_bounds is not None:
                return _split_and_emit(
                    dev_flat, cpu_flat, sizes, pin_bounds, out, op_idx
                )

    end = op_idx + sizes.size
    out[0][op_idx:end] = dev_flat
    out[1][op_idx:end] = cpu_flat
    out[2][op_idx:end] = sizes
    return end
