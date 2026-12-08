# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Platform-independent CPU offloading worker.

Copy planning, transfer queues and local host-memory allocation live here.
Copies, streams/events and host registration go through the `CopyEngine` and
`DeviceRuntime` contracts; device selection, synchronization and pinned host
allocation use `torch` directly.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalPageMapping,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

logger = init_logger(__name__)


class TensorRows(NamedTuple):
    """Where the rows of a 2D int8 KV tensor are: row i starts at
    `base + i * stride` and holds `size` bytes. Copy plans need nothing
    more, so they can address memory that this process has not allocated."""

    base: int
    stride: int
    size: int
    num_rows: int

    @classmethod
    def of(cls, tensor: torch.Tensor) -> "TensorRows":
        num_rows, size = tensor.shape
        return cls(tensor.data_ptr(), tensor.stride(0), size, num_rows)


class _UniformDirectGroup(NamedTuple):
    """Precomputed metadata for a direct-layout group whose refs all share the
    same page size, CPU row size (== blocks_per_chunk * page_size), and CPU
    row stride, allowing vectorized 2D planning across all layers at once."""

    page_size: int
    cpu_stride: int
    is_contiguous_rows: bool
    cpu_bases: np.ndarray  # shape (num_refs,), uint64


def compute_sub_block_ptrs(
    block_ids: np.ndarray,
    blocks_per_chunk: int,
    output: np.ndarray,
    rows: TensorRows,
    skip_count: int = 0,
):
    """Compute byte pointers for sub-blocks of the given block IDs.

    Each block in block_ids contains blocks_per_chunk sub-blocks.
    The pointer for sub-block j of block b is:
        base_ptr + b * row_stride + j * block_page_size

    where block_page_size = rows.size // blocks_per_chunk (device page size).

    This handles tensors where row_stride != blocks_per_chunk * block_page_size
    (e.g. non-contiguous CPU tensors).

    Args:
        block_ids: array of block IDs at the tensor's native granularity.
        blocks_per_chunk: number of sub-blocks per block.
        output: pre-allocated pointer array to write pointers into.
        rows: the rows of the source or destination tensor.
        skip_count: sub-blocks to skip in the first block.

    """
    assert skip_count < blocks_per_chunk

    num_sub_blocks = len(output)
    base_ptr = rows.base
    row_stride = rows.stride

    if blocks_per_chunk == 1:
        # Fast path: 1:1 mapping, no sub-block expansion needed.
        output[:] = base_ptr + block_ids.astype(np.uint64)[:num_sub_blocks] * row_stride
        return

    # Vectorized expansion for blocks_per_chunk > 1.
    assert rows.size % blocks_per_chunk == 0
    block_page_size = rows.size // blocks_per_chunk
    sub_offsets = np.arange(blocks_per_chunk, dtype=np.uint64) * block_page_size
    # (num_blocks, 1) + (1, blocks_per_chunk) -> (num_blocks, blocks_per_chunk)
    all_ptrs = (
        base_ptr + block_ids.astype(np.uint64)[:, np.newaxis] * row_stride
    ) + sub_offsets[np.newaxis, :]
    # Flatten and apply skip_count / truncation
    flat = all_ptrs.ravel()
    output[:] = flat[skip_count : skip_count + num_sub_blocks]


class CopyPlan(NamedTuple):
    """Precomputed fragment-copy template for one data ref under the canonical
    CPU layout, unrolled from the ref's mapped runs. Offsets are relative to
    the per-block base pointers on each side."""

    frag_offsets_src: np.ndarray
    frag_offsets_dst: np.ndarray
    frag_sizes: np.ndarray
    total_bytes: int

    @property
    def num_frags(self) -> int:
        return len(self.frag_sizes)


def _build_copy_plan(ref: CanonicalKVCacheRef, device_to_cpu: bool) -> CopyPlan:
    """Unroll one data ref's mapped runs into a per-fragment CopyPlan."""
    mapping = ref.mapping
    assert mapping is not None
    local: list[int] = []
    canonical: list[int] = []
    sizes: list[int] = []
    for run in mapping.runs:
        for i in range(run.num_fragments):
            local.append(run.local_offset + i * run.local_stride)
            canonical.append(run.canonical_offset + i * run.canonical_stride)
            sizes.append(run.fragment_size)
    src, dst = (local, canonical) if device_to_cpu else (canonical, local)
    return CopyPlan(
        frag_offsets_src=np.asarray(src, dtype=np.uint64),
        frag_offsets_dst=np.asarray(dst, dtype=np.uint64),
        frag_sizes=np.asarray(sizes, dtype=np.int64),
        total_bytes=sum(sizes),
    )


def _canonical_page_ids(
    block_ids: np.ndarray, blocks_per_chunk: int, count: int, skip_count: int
) -> np.ndarray:
    """Global canonical page ids matching compute_sub_block_ptrs' enumeration.
    These identify canonical pages consistently across ranks, so they key
    CanonicalPageMapping.is_writer rotation."""
    if blocks_per_chunk == 1:
        return block_ids[:count]
    flat = (
        block_ids[:, np.newaxis] * blocks_per_chunk + np.arange(blocks_per_chunk)
    ).ravel()
    return flat[skip_count : skip_count + count]


def _canonical_block_sizes(
    layer_refs_per_group: list[list[CanonicalKVCacheRef]], num_tensors: int
) -> list[int]:
    """Canonical CPU bytes per device block for each tensor, taken from the refs'
    mappings. Requires every ref to carry a mapping."""
    canonical_bytes_per_block = [0] * num_tensors
    for layer_refs in layer_refs_per_group:
        for ref in layer_refs:
            assert ref.mapping is not None
            canonical_bytes_per_block[ref.tensor_idx] = max(
                canonical_bytes_per_block[ref.tensor_idx],
                ref.mapping.canonical_page_size_bytes,
            )
    assert all(size > 0 for size in canonical_bytes_per_block)
    return canonical_bytes_per_block


# Bound registration size to avoid driver limits on large host allocations.
MAX_HOST_REGISTER_CHUNK_BYTES = 64 * 1024**3
# Amortize per-call overhead with the bytes not registered in each row.
MIN_HOST_REGISTER_SAVED_BYTES = 3 * 1024**2


def _find_layer_major_pin_cut(
    pos: int,
    target: int,
    end: int,
    page_size: int,
    slabs: list[tuple[int, int, int]],
) -> int:
    """Return a page-aligned cut in (pos, end] that does not split any block
    of any layer-major tensor slab.

    Prefers the largest safe cut <= target; if none exists in (pos, target],
    advances to the first safe cut > pos (at most end).
    """
    cut = target
    shrinking = True
    while cut < end:
        for v_start, v_end, block_bytes in slabs:
            if not (v_start < cut < v_end):
                continue
            g = math.gcd(page_size, block_bytes)
            if v_start % g == 0:
                step = math.lcm(page_size, block_bytes)
                mod = page_size // g
                k0 = (-(v_start // g) * pow(block_bytes // g, -1, mod)) % mod
                first_cut = v_start + k0 * block_bytes
                if shrinking and first_cut <= cut:
                    cand = first_cut + ((cut - first_cut) // step) * step
                    if cand > pos:
                        return cand
                # Advance forward to the first page-aligned block boundary > pos
                # inside this slab, or past the slab if none fits.
                shrinking = False
                if first_cut > pos:
                    nxt = first_cut
                else:
                    nxt = first_cut + ((pos - first_cut) // step + 1) * step
                if nxt < v_end:
                    return min(nxt, end)
            else:
                shrinking = False
            cut = min(round_up(v_end, page_size), end)
            break
        else:
            return cut
    return end


def _iter_layer_major_pin_ranges(
    region: SharedOffloadRegion,
    base_ranges: Iterator[tuple[int, int]] | Sequence[tuple[int, int]],
    max_chunk_bytes: int,
) -> Iterator[tuple[int, int]]:
    """Split contiguous page-aligned ranges of a layer-major region into chunks
    of at most `max_chunk_bytes` (unless a block-safe boundary lies further) so
    no single tensor block straddles two host-memory registrations."""
    page_size = region.page_size
    chunk_limit = max(max_chunk_bytes // page_size, 1) * page_size
    slabs = sorted(
        (
            v.storage_offset(),
            v.storage_offset() + v.shape[0] * v.shape[1],
            v.shape[1],
        )
        for v in region._views
        if v.shape[0] > 0 and v.shape[1] > 0
    )
    for start, length in base_ranges:
        end = start + length
        pos = start
        while pos < end:
            if end - pos <= chunk_limit:
                yield pos, end - pos
                break
            target = pos + chunk_limit
            cut = (
                _find_layer_major_pin_cut(pos, target, end, page_size, slabs)
                if slabs
                else target
            )
            yield pos, cut - pos
            pos = cut


def pin_mmap_region(
    region: SharedOffloadRegion,
    worker_slot_only: bool = False,
    should_stop: Callable[[], bool] | None = None,
    max_chunk_bytes: int | None = None,
    pace: float = 0.0,
) -> None:
    """Register row-aligned chunks or this worker's slots, rolling back on failure
    or when should_stop() turns true.

    pace > 0 sleeps that multiple of each registration's duration after it:
    back-to-back registrations hold a CUDA driver lock that starves other
    threads' CUDA calls, which stalls serving while this runs in the background.
    """
    registrar = region.registrar
    rank = region.rank
    base_ptr = region._base.data_ptr()
    total_size = region.total_size_bytes
    # Chunks end on block-row boundaries, which are page aligned, so neither the
    # driver's page rounding nor any single block transfer straddles two
    # registrations.
    max_chunk_bytes = max_chunk_bytes or MAX_HOST_REGISTER_CHUNK_BYTES
    stride, slot, page = region._row_stride, region.cpu_page_size, region.page_size
    min_savings = max(page, MIN_HOST_REGISTER_SAVED_BYTES)
    pin_worker_slots = (
        worker_slot_only and region.rank is not None and stride - slot >= min_savings
    )
    if not pin_worker_slots:
        reason = (
            "whole-region layout requested"
            if not worker_slot_only
            else "no worker rank"
            if region.rank is None
            else f"less than {min_savings} bytes saved per row"
        )
        logger.info(
            "Registering full CPU offload region rank=%s (row=%d, slot=%d bytes): %s",
            rank,
            stride,
            slot,
            reason,
        )

    ranges: Iterator[tuple[int, int]]
    if getattr(region, "layer_major", False):
        base_ranges: Iterator[tuple[int, int]] | Sequence[tuple[int, int]] = (
            region.iter_worker_slot_ranges() if pin_worker_slots else ((0, total_size),)
        )
        ranges = _iter_layer_major_pin_ranges(region, base_ranges, max_chunk_bytes)
    elif pin_worker_slots:
        # Round each slot out to pages; the worker's next slot is a page away.
        ranges = region.iter_worker_slot_ranges()
    else:
        rows_per_chunk = max(max_chunk_bytes // stride, 1)
        chunk_size = rows_per_chunk * stride
        ranges = (
            (offset, min(chunk_size, total_size - offset))
            for offset in range(0, total_size, chunk_size)
        )

    # Register, drain and roll back through the same helper, so a failed
    # chunk leaves neither a pending error nor a partly pinned region.
    addresses: list[int] = []
    registered_bytes = 0
    for offset, size in ranges:
        address = base_ptr + offset
        t0 = time.monotonic()
        stopped = should_stop is not None and should_stop()
        if not stopped and registrar.register_host(address, size):
            addresses.append(address)
            registered_bytes += size
            if pace > 0:
                time.sleep((time.monotonic() - t0) * pace)
            continue
        if not stopped:
            logger.warning(
                "host_register failed for rank=%d at %.2f of %.2f GB; "
                "the offload region stays pageable",
                rank,
                offset / 1e9,
                total_size / 1e9,
            )
        for registered in reversed(addresses):
            registrar.unregister_host(registered)
        return

    region.pinned_addresses.extend(addresses)
    region.is_pinned = True
    logger.debug(
        "Host-registered mmap region rank=%d %.2f GB in %d chunk(s)",
        rank,
        registered_bytes / 1e9,
        len(addresses),
    )


@dataclass(slots=True)
class Transfer:
    job_id: int
    stream: CopyStream
    num_bytes: int
    batch: CopyBatch
    failed: bool = False


class CopyPlanner:
    """Computes the copy descriptors of transfers in one direction, either
    CPU->device or device->CPU, from the resolved device pointers and where the
    rows of each CPU KV tensor are."""

    def __init__(
        self,
        cpu_rows: list[TensorRows],
        blocks_per_chunk: int,
        layer_refs_per_group: list[list[CanonicalKVCacheRef]],
        device_to_cpu: bool,
        canonical_layout: bool = False,
        pin_addresses: list[int] | None = None,
    ):
        """Initialize a CopyPlanner.

        Args:
            cpu_rows: rows of each CPU KV cache tensor, one CPU chunk each.
            blocks_per_chunk: number of device blocks per CPU chunk.
            layer_refs_per_group: list of CanonicalKVCacheRef per group.
            device_to_cpu: if True, transfer from device to CPU; otherwise CPU
                to device.
            canonical_layout: if True, CPU pages use the canonical layout
                described by the refs' mappings.
            pin_addresses: optional live list of host-registered chunk start
                addresses (from `SharedOffloadRegion.pinned_addresses`) so
                coalesced descriptors never straddle two registrations.

        """
        assert len(cpu_rows) > 0

        self.cpu_rows = cpu_rows
        self.device_to_cpu: bool = device_to_cpu
        self.layer_refs_per_group = layer_refs_per_group
        self.blocks_per_chunk = blocks_per_chunk
        self._pin_addresses = pin_addresses
        self._cached_pin_len = 0
        self._pin_interior_bounds: np.ndarray | None = None

        # Per (group, ref) static copy plans for the canonical layout
        self._canonical_copy_plans: list[list[CopyPlan]] | None = (
            [
                [_build_copy_plan(ref, device_to_cpu) for ref in layer_refs]
                for layer_refs in layer_refs_per_group
            ]
            if canonical_layout
            else None
        )
        self._fill_group_ops = (
            self._fill_canonical_ops if canonical_layout else self._fill_direct_ops
        )
        # Reusable per-block base-pointer scratch for the canonical fill,
        # sized to the largest possible group (grown on demand)
        num_scratch_blocks = cpu_rows[0].num_rows if canonical_layout else 0
        self._scratch_bases_cpu = np.empty(num_scratch_blocks, dtype=np.uint64)
        self._uniform_groups: list[_UniformDirectGroup | None] = (
            []
            if canonical_layout
            else [
                self._build_uniform_group(layer_refs, cpu_rows, blocks_per_chunk)
                for layer_refs in layer_refs_per_group
            ]
        )

    @staticmethod
    def _build_uniform_group(
        layer_refs: list[CanonicalKVCacheRef],
        cpu_rows: list[TensorRows],
        blocks_per_chunk: int,
    ) -> _UniformDirectGroup | None:
        if not layer_refs:
            return None
        first_ref = layer_refs[0]
        page_size = first_ref.page_size_bytes
        if page_size <= 0:
            return None
        first_row = cpu_rows[first_ref.tensor_idx]
        expected_size = blocks_per_chunk * page_size
        if first_row.size != expected_size:
            return None
        cpu_stride = first_row.stride
        bases = np.empty(len(layer_refs), dtype=np.uint64)
        for i, ref in enumerate(layer_refs):
            row = cpu_rows[ref.tensor_idx]
            if (
                ref.page_size_bytes != page_size
                or row.size != expected_size
                or row.stride != cpu_stride
            ):
                return None
            bases[i] = row.base
        return _UniformDirectGroup(
            page_size=page_size,
            cpu_stride=cpu_stride,
            is_contiguous_rows=(cpu_stride == expected_size),
            cpu_bases=bases,
        )

    def _get_pin_interior_bounds(self) -> np.ndarray | None:
        """Sorted interior registration boundary addresses when the host region
        was pinned in multiple chunks, or None when <= 1 chunk exists."""
        addrs = self._pin_addresses
        if not addrs or len(addrs) <= 1:
            return None
        if len(addrs) != self._cached_pin_len:
            self._pin_interior_bounds = np.asarray(sorted(addrs)[1:], dtype=np.uint64)
            self._cached_pin_len = len(addrs)
        return self._pin_interior_bounds

    @staticmethod
    def _emit_single_run(
        dev_ptr: int,
        cpu_ptr: int,
        run_bytes: int,
        pin_bounds: np.ndarray | None,
        dev_out: np.ndarray,
        cpu_out: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> int:
        if pin_bounds is not None:
            b_idx = int(np.searchsorted(pin_bounds, np.uint64(cpu_ptr), side="right"))
            b_end = int(
                np.searchsorted(
                    pin_bounds, np.uint64(cpu_ptr + run_bytes - 1), side="right"
                )
            )
            while b_idx < b_end:
                cut = int(pin_bounds[b_idx])
                seg = cut - cpu_ptr
                dev_out[op_idx] = dev_ptr
                cpu_out[op_idx] = cpu_ptr
                all_sizes[op_idx] = seg
                op_idx += 1
                dev_ptr += seg
                cpu_ptr = cut
                run_bytes -= seg
                b_idx += 1
        dev_out[op_idx] = dev_ptr
        cpu_out[op_idx] = cpu_ptr
        all_sizes[op_idx] = run_bytes
        return op_idx + 1

    @staticmethod
    def _emit_coalesced_runs(
        dev_starts: np.ndarray,
        cpu_starts: np.ndarray,
        run_sizes: np.ndarray,
        pin_bounds: np.ndarray | None,
        dev_out: np.ndarray,
        cpu_out: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> int:
        if pin_bounds is not None:
            i0 = np.searchsorted(pin_bounds, cpu_starts, side="right")
            i1 = np.searchsorted(
                pin_bounds,
                cpu_starts + run_sizes.astype(np.uint64) - np.uint64(1),
                side="right",
            )
            if not np.array_equal(i0, i1):
                for j in range(len(run_sizes)):
                    d_ptr = int(dev_starts[j])
                    c_ptr = int(cpu_starts[j])
                    rem = int(run_sizes[j])
                    b_idx = int(i0[j])
                    b_end = int(i1[j])
                    while b_idx < b_end:
                        cut = int(pin_bounds[b_idx])
                        seg = cut - c_ptr
                        dev_out[op_idx] = d_ptr
                        cpu_out[op_idx] = c_ptr
                        all_sizes[op_idx] = seg
                        op_idx += 1
                        d_ptr += seg
                        c_ptr = cut
                        rem -= seg
                        b_idx += 1
                    dev_out[op_idx] = d_ptr
                    cpu_out[op_idx] = c_ptr
                    all_sizes[op_idx] = rem
                    op_idx += 1
                return op_idx
        end_idx = op_idx + len(run_sizes)
        dev_out[op_idx:end_idx] = dev_starts
        cpu_out[op_idx:end_idx] = cpu_starts
        all_sizes[op_idx:end_idx] = run_sizes
        return end_idx

    def _estimate_max_copy_ops(self, group_sizes: Sequence[int]) -> int:
        """Upper bound on the number of copy descriptors for a transfer.

        Direct transfers may fill fewer when contiguous runs are coalesced;
        canonical transfers may fill fewer when writer rotation drops blocks
        this rank does not write."""
        num_copy_ops = 0
        for g_idx, (group_size, layer_refs) in enumerate(
            zip(group_sizes, self.layer_refs_per_group)
        ):
            if self._canonical_copy_plans is None:
                num_copy_ops += group_size * len(layer_refs)
            else:
                num_copy_ops += group_size * sum(
                    plan.num_frags for plan in self._canonical_copy_plans[g_idx]
                )
        return num_copy_ops

    def _fill_uniform_direct_ops(
        self,
        ug: _UniformDirectGroup,
        device_ptrs: DevicePointers,
        dev_ptr_offset: int,
        cpu_ids_u64: np.ndarray,
        group_size: int,
        cpu_skip_count: int,
        pin_bounds: np.ndarray | None,
        dev_out: np.ndarray,
        cpu_out: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> tuple[int, int] | None:
        """Vectorized 2D fast path when every ref in the group shares the same
        page size and CPU row stride, and all layers share the same device
        contiguity breaks. Returns None to fall back to per-ref planning."""
        num_layers = len(ug.cpu_bases)
        page_size = ug.page_size
        page_u64 = np.uint64(page_size)
        stride_u64 = np.uint64(ug.cpu_stride)
        bpc = self.blocks_per_chunk
        total_bytes = num_layers * group_size * page_size
        dev_2d = device_ptrs.ptrs[
            dev_ptr_offset : dev_ptr_offset + num_layers * group_size
        ].reshape(num_layers, group_size)

        flat_q: np.ndarray | None = None
        flat_s: np.ndarray | None = None
        can_coalesce = group_size > 1 and (ug.is_contiguous_rows or bpc > 1)

        if can_coalesce:
            if ug.is_contiguous_rows:
                if bpc == 1:
                    ids = cpu_ids_u64[:group_size]
                    cpu_breaks = ids[1:] != ids[:-1] + np.uint64(1)
                else:
                    flat_k = np.arange(
                        cpu_skip_count,
                        cpu_skip_count + group_size,
                        dtype=np.uint64,
                    )
                    flat_q = flat_k // np.uint64(bpc)
                    flat_s = flat_k % np.uint64(bpc)
                    linear = cpu_ids_u64[flat_q] * np.uint64(bpc) + flat_s
                    cpu_breaks = linear[1:] != linear[:-1] + np.uint64(1)
            else:
                flat_k = np.arange(
                    cpu_skip_count,
                    cpu_skip_count + group_size,
                    dtype=np.uint64,
                )
                flat_q = flat_k // np.uint64(bpc)
                flat_s = flat_k % np.uint64(bpc)
                cpu_breaks = flat_s[1:] == 0

            breaks: np.ndarray | None = None
            if not cpu_breaks.any():
                # Common contiguous CPU case: contiguous slice check, no gather.
                dev_breaks_2d = dev_2d[:, 1:] != dev_2d[:, :-1] + page_u64
                if num_layers > 1 and not np.all(dev_breaks_2d == dev_breaks_2d[0]):
                    return None
                breaks = dev_breaks_2d[0]
            elif not cpu_breaks.all():
                cpu_keep = np.flatnonzero(~cpu_breaks)
                dev_breaks_keep = (
                    dev_2d[:, cpu_keep + 1] != dev_2d[:, cpu_keep] + page_u64
                )
                if num_layers > 1 and not np.all(dev_breaks_keep == dev_breaks_keep[0]):
                    return None
                if not dev_breaks_keep[0].all():
                    breaks = np.ones(group_size - 1, dtype=bool)
                    breaks[cpu_keep] = dev_breaks_keep[0]

            if breaks is not None:
                if not breaks.any():
                    # Single contiguous run per layer.
                    if bpc == 1:
                        rel0 = np.uint64(int(cpu_ids_u64[0]) * ug.cpu_stride)
                    else:
                        assert flat_q is not None and flat_s is not None
                        rel0 = np.uint64(
                            int(cpu_ids_u64[flat_q[0]]) * ug.cpu_stride
                            + int(flat_s[0]) * page_size
                        )
                    dev_starts = dev_2d[:, 0]
                    if pin_bounds is None:
                        end_idx = op_idx + num_layers
                        dev_out[op_idx:end_idx] = dev_starts
                        np.add(ug.cpu_bases, rel0, out=cpu_out[op_idx:end_idx])
                        all_sizes[op_idx:end_idx] = group_size * page_size
                        return end_idx, total_bytes
                    cpu_starts = ug.cpu_bases + rel0
                    run_sizes = np.full(
                        num_layers, group_size * page_size, dtype=np.int64
                    )
                    op_idx = self._emit_coalesced_runs(
                        dev_starts,
                        cpu_starts,
                        run_sizes,
                        pin_bounds,
                        dev_out,
                        cpu_out,
                        all_sizes,
                        op_idx,
                    )
                    return op_idx, total_bytes

                if not breaks.all():
                    break_idx = np.flatnonzero(breaks)
                    num_runs = len(break_idx) + 1
                    starts = np.empty(num_runs, dtype=np.intp)
                    starts[0] = 0
                    starts[1:] = break_idx + 1
                    counts = np.diff(starts, append=group_size)
                    if bpc == 1:
                        rel_starts = cpu_ids_u64[starts] * stride_u64
                    else:
                        assert flat_q is not None and flat_s is not None
                        rel_starts = (
                            cpu_ids_u64[flat_q[starts]] * stride_u64
                            + flat_s[starts] * page_u64
                        )
                    run_sizes_1d = counts * page_size
                    if pin_bounds is None:
                        end_idx = op_idx + num_layers * num_runs
                        dev_out[op_idx:end_idx].reshape(num_layers, num_runs)[:] = (
                            dev_2d[:, starts]
                        )
                        np.add(
                            ug.cpu_bases[:, np.newaxis],
                            rel_starts[np.newaxis, :],
                            out=cpu_out[op_idx:end_idx].reshape(num_layers, num_runs),
                        )
                        all_sizes[op_idx:end_idx].reshape(num_layers, num_runs)[:] = (
                            run_sizes_1d
                        )
                        return end_idx, total_bytes
                    dev_starts = dev_2d[:, starts].ravel()
                    cpu_starts = (
                        ug.cpu_bases[:, np.newaxis] + rel_starts[np.newaxis, :]
                    ).ravel()
                    run_sizes = np.broadcast_to(
                        run_sizes_1d, (num_layers, num_runs)
                    ).ravel()
                    op_idx = self._emit_coalesced_runs(
                        dev_starts,
                        cpu_starts,
                        run_sizes,
                        pin_bounds,
                        dev_out,
                        cpu_out,
                        all_sizes,
                        op_idx,
                    )
                    return op_idx, total_bytes

        # Uncoalesced vectorized fill across all layers at once.
        total_ops = num_layers * group_size
        end_idx = op_idx + total_ops
        dev_out[op_idx:end_idx] = dev_2d.ravel()
        if bpc == 1:
            rel_all = cpu_ids_u64[:group_size] * stride_u64
        else:
            if flat_q is None:
                flat_k = np.arange(
                    cpu_skip_count,
                    cpu_skip_count + group_size,
                    dtype=np.uint64,
                )
                flat_q = flat_k // np.uint64(bpc)
                flat_s = flat_k % np.uint64(bpc)
            assert flat_s is not None
            rel_all = cpu_ids_u64[flat_q] * stride_u64 + flat_s * page_u64
        np.add(
            ug.cpu_bases[:, np.newaxis],
            rel_all[np.newaxis, :],
            out=cpu_out[op_idx:end_idx].reshape(num_layers, group_size),
        )
        all_sizes[op_idx:end_idx] = page_size
        return end_idx, total_bytes

    def _fill_direct_ops(
        self,
        g_idx: int,
        device_ptrs: DevicePointers,
        dev_ptr_offset: int,
        cpu_block_ids: np.ndarray,
        group_size: int,
        cpu_skip_count: int,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the direct (worker-private)
        layout, coalescing runs that are contiguous on both device and CPU.

        Returns (op_idx past the filled descriptors, bytes added)."""
        if group_size == 0:
            return op_idx, 0

        dev_out, cpu_out = (
            (all_src, all_dst) if self.device_to_cpu else (all_dst, all_src)
        )
        bpc = self.blocks_per_chunk
        cpu_ids_u64 = cpu_block_ids.astype(np.uint64, copy=False)
        pin_bounds = self._get_pin_interior_bounds()

        ug = self._uniform_groups[g_idx]
        if ug is not None:
            result = self._fill_uniform_direct_ops(
                ug,
                device_ptrs,
                dev_ptr_offset,
                cpu_ids_u64,
                group_size,
                cpu_skip_count,
                pin_bounds,
                dev_out,
                cpu_out,
                all_sizes,
                op_idx,
            )
            if result is not None:
                return result

        # Lazily computed per-group CPU contiguity break masks (reused across
        # all layers in the group that share the same CPU layout class).
        lm_cpu_breaks: np.ndarray | None = None
        cm_cpu_breaks: np.ndarray | None = None
        flat_q: np.ndarray | None = None
        flat_s: np.ndarray | None = None

        num_bytes = 0
        for d, data_ref in enumerate(self.layer_refs_per_group[g_idx]):
            t_idx = data_ref.tensor_idx
            page_size = data_ref.page_size_bytes
            cpu_row = self.cpu_rows[t_idx]
            ptr_start = dev_ptr_offset + d * group_size
            dev_ptrs = device_ptrs.ptrs[ptr_start : ptr_start + group_size]
            num_bytes += group_size * page_size

            block_page_matches = page_size > 0 and cpu_row.size == bpc * page_size
            is_contiguous_rows = block_page_matches and cpu_row.stride == cpu_row.size
            can_coalesce = (
                group_size > 1
                and block_page_matches
                and (is_contiguous_rows or bpc > 1)
            )

            if can_coalesce:
                if is_contiguous_rows:
                    if lm_cpu_breaks is None:
                        if bpc == 1:
                            ids = cpu_ids_u64[:group_size]
                            lm_cpu_breaks = ids[1:] != ids[:-1] + np.uint64(1)
                        else:
                            flat_k = np.arange(
                                cpu_skip_count,
                                cpu_skip_count + group_size,
                                dtype=np.uint64,
                            )
                            flat_q = flat_k // np.uint64(bpc)
                            flat_s = flat_k % np.uint64(bpc)
                            linear = cpu_ids_u64[flat_q] * np.uint64(bpc) + flat_s
                            lm_cpu_breaks = linear[1:] != linear[:-1] + np.uint64(1)
                    cpu_breaks = lm_cpu_breaks
                else:
                    # Chunk-major with bpc > 1: sub-blocks inside the same
                    # chunk are contiguous; chunk boundaries always break.
                    if cm_cpu_breaks is None:
                        if flat_q is None:
                            flat_k = np.arange(
                                cpu_skip_count,
                                cpu_skip_count + group_size,
                                dtype=np.uint64,
                            )
                            flat_q = flat_k // np.uint64(bpc)
                            flat_s = flat_k % np.uint64(bpc)
                        assert flat_s is not None
                        cm_cpu_breaks = flat_s[1:] == 0
                    cpu_breaks = cm_cpu_breaks

                if not cpu_breaks.all():
                    dev_breaks = dev_ptrs[1:] != dev_ptrs[:-1] + np.uint64(page_size)
                    breaks = cpu_breaks | dev_breaks
                    if not breaks.any():
                        if bpc == 1:
                            c_start = (
                                cpu_row.base + int(cpu_ids_u64[0]) * cpu_row.stride
                            )
                        else:
                            assert flat_q is not None and flat_s is not None
                            c_start = (
                                cpu_row.base
                                + int(cpu_ids_u64[flat_q[0]]) * cpu_row.stride
                                + int(flat_s[0]) * page_size
                            )
                        op_idx = self._emit_single_run(
                            int(dev_ptrs[0]),
                            c_start,
                            group_size * page_size,
                            pin_bounds,
                            dev_out,
                            cpu_out,
                            all_sizes,
                            op_idx,
                        )
                        continue
                    if not breaks.all():
                        break_idx = np.flatnonzero(breaks)
                        starts = np.empty(len(break_idx) + 1, dtype=np.intp)
                        starts[0] = 0
                        starts[1:] = break_idx + 1
                        counts = np.diff(starts, append=group_size)
                        base_u64 = np.uint64(cpu_row.base)
                        stride_u64 = np.uint64(cpu_row.stride)
                        if bpc == 1:
                            c_starts = base_u64 + cpu_ids_u64[starts] * stride_u64
                        else:
                            assert flat_q is not None and flat_s is not None
                            c_starts = (
                                base_u64
                                + cpu_ids_u64[flat_q[starts]] * stride_u64
                                + flat_s[starts] * np.uint64(page_size)
                            )
                        op_idx = self._emit_coalesced_runs(
                            dev_ptrs[starts],
                            c_starts,
                            counts * page_size,
                            pin_bounds,
                            dev_out,
                            cpu_out,
                            all_sizes,
                            op_idx,
                        )
                        continue

            end_idx = op_idx + group_size
            dev_out[op_idx:end_idx] = dev_ptrs
            compute_sub_block_ptrs(
                cpu_block_ids,
                bpc,
                cpu_out[op_idx:end_idx],
                cpu_row,
                skip_count=cpu_skip_count,
            )
            all_sizes[op_idx:end_idx] = page_size
            op_idx = end_idx
        return op_idx, num_bytes

    def _fill_canonical_ops(
        self,
        g_idx: int,
        device_ptrs: DevicePointers,
        dev_ptr_offset: int,
        cpu_block_ids: np.ndarray,
        group_size: int,
        cpu_skip_count: int,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the canonical layout:
        scatter each block through the ref's precomputed CopyPlan, keeping
        only the blocks this rank writes.

        Returns (op_idx past the filled descriptors, bytes added)."""
        assert self._canonical_copy_plans is not None
        if group_size > len(self._scratch_bases_cpu):
            self._scratch_bases_cpu = np.empty(group_size, dtype=np.uint64)

        num_bytes = 0
        for d, (plan, data_ref) in enumerate(
            zip(
                self._canonical_copy_plans[g_idx],
                self.layer_refs_per_group[g_idx],
            )
        ):
            if plan.num_frags == 0:
                continue
            t_idx = data_ref.tensor_idx

            # 1. Base byte pointer of every block on each side
            ptr_start = dev_ptr_offset + d * group_size
            dev_bases = device_ptrs.ptrs[ptr_start : ptr_start + group_size]
            cpu_bases = self._scratch_bases_cpu[:group_size]
            compute_sub_block_ptrs(
                cpu_block_ids,
                self.blocks_per_chunk,
                cpu_bases,
                self.cpu_rows[t_idx],
                skip_count=cpu_skip_count,
            )

            if self.device_to_cpu:
                block_bases_src = dev_bases
                block_bases_dst = cpu_bases
            else:
                block_bases_src = cpu_bases
                block_bases_dst = dev_bases

            # 2. On store, keep only the blocks this rank is elected to write
            mapping = data_ref.mapping
            assert mapping is not None
            if self.device_to_cpu and mapping.num_writers > 1:
                block_bases_src, block_bases_dst = self._filter_writer_blocks(
                    block_bases_src,
                    block_bases_dst,
                    mapping,
                    cpu_block_ids,
                    group_size,
                    cpu_skip_count,
                )
            num_active_blocks = len(block_bases_src)

            # 3. Expand (block base + fragment offset) into one descriptor
            #    per (block, fragment), writing straight into the descriptor
            #    buffers: reshaping a contiguous 1D slice is a view, so the
            #    broadcasts below allocate nothing
            end_idx = op_idx + num_active_blocks * plan.num_frags
            np.add(
                block_bases_src[:, None],
                plan.frag_offsets_src[None, :],
                out=all_src[op_idx:end_idx].reshape(num_active_blocks, plan.num_frags),
            )
            np.add(
                block_bases_dst[:, None],
                plan.frag_offsets_dst[None, :],
                out=all_dst[op_idx:end_idx].reshape(num_active_blocks, plan.num_frags),
            )
            all_sizes[op_idx:end_idx].reshape(num_active_blocks, plan.num_frags)[:] = (
                plan.frag_sizes
            )
            num_bytes += num_active_blocks * plan.total_bytes
            op_idx = end_idx
        return op_idx, num_bytes

    def _filter_writer_blocks(
        self,
        block_bases_src: np.ndarray,
        block_bases_dst: np.ndarray,
        mapping: CanonicalPageMapping,
        cpu_block_ids: np.ndarray,
        group_size: int,
        cpu_skip_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep only the blocks this rank writes: replicated ranks take turns
        writing shared canonical pages, keyed by the rank-consistent CPU-side
        canonical page id."""
        cpu_page_ids = _canonical_page_ids(
            cpu_block_ids,
            self.blocks_per_chunk,
            group_size,
            cpu_skip_count,
        )
        writer_mask = mapping.is_writer(cpu_page_ids)
        return block_bases_src[writer_mask], block_bases_dst[writer_mask]

    def _fill_ops(
        self,
        device_ptrs: DevicePointers,
        cpu_spec: BlockIDsLoadStoreSpec,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
    ) -> tuple[int, int]:
        """Fill the copy descriptors of one transfer.

        Returns (number of descriptors filled, bytes they copy)."""
        cpu_blocks = cpu_spec.block_ids
        assert cpu_blocks.ndim == 1
        num_cpu_blocks = len(cpu_blocks)

        cpu_offset = 0
        op_idx = 0
        num_transfer_bytes = 0
        for g in iter_pointer_groups(device_ptrs, self.blocks_per_chunk):
            cpu_end_offset = cpu_offset + g.n_chunks
            assert cpu_end_offset <= num_cpu_blocks

            op_idx, group_bytes = self._fill_group_ops(
                g.group_idx,
                device_ptrs=device_ptrs,
                dev_ptr_offset=g.dev_ptr_offset,
                cpu_block_ids=cpu_blocks[cpu_offset:cpu_end_offset],
                group_size=g.group_size,
                cpu_skip_count=g.skip,
                all_src=all_src,
                all_dst=all_dst,
                all_sizes=all_sizes,
                op_idx=op_idx,
            )
            num_transfer_bytes += group_bytes
            cpu_offset = cpu_end_offset

        assert cpu_offset == num_cpu_blocks
        assert op_idx <= len(all_sizes)
        return op_idx, num_transfer_bytes


class SingleDirectionOffloadingHandler(CopyPlanner):
    """Handles transfers for a single direction, either CPU->device or
    device->CPU.
    Transfers are guaranteed to be executed in order of their submission.
    Each transfer uses a unique stream, and its stream will start
    executing only after the streams of previous transfers have finished.
    """

    def __init__(
        self,
        cpu_tensors: list[torch.Tensor],
        blocks_per_chunk: int,
        layer_refs_per_group: list[list[CanonicalKVCacheRef]],
        device_to_cpu: bool,
        canonical_layout: bool = False,
        *,
        engine: CopyEngine,
        pin_addresses: list[int] | None = None,
    ):
        """Initialize a SingleDirectionOffloadingHandler.

        Args:
            cpu_tensors: list of CPU KV cache tensors.
                Each of shape (num_cpu_blocks, cpu_page_size_bytes) with dtype int8.
            blocks_per_chunk: number of device blocks per CPU chunk.
            layer_refs_per_group: list of CanonicalKVCacheRef per group.
            device_to_cpu: if True, transfer from device to CPU; otherwise CPU
                to device.
            canonical_layout: if True, CPU pages use the canonical layout
                described by the refs' mappings.
            engine: copy engine for this direction.
            pin_addresses: optional live list of host-registered chunk start
                addresses so coalesced descriptors never straddle registrations.

        """
        for cpu_tensor in cpu_tensors:
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
        super().__init__(
            [TensorRows.of(t) for t in cpu_tensors],
            blocks_per_chunk,
            layer_refs_per_group,
            device_to_cpu,
            canonical_layout,
            pin_addresses=pin_addresses,
        )
        # Kept alive while their rows are addressed.
        self.cpu_tensors = cpu_tensors
        self._engine = engine

        # job_id -> transfer
        self._job_transfers: dict[int, Transfer] = {}
        # queue of transfers
        self._transfers: deque[Transfer] = deque()
        # streams available for re-use
        self._stream_pool: list[CopyStream] = []
        # descriptor batches available for re-use
        self._buffer_pool: list[CopyBatch] = []

    def transfer_async(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: BlockIDsLoadStoreSpec,
    ) -> bool:
        num_copy_ops = self._estimate_max_copy_ops(device_ptrs.group_block_counts)

        # reuse a pooled batch, growing it if this transfer needs more room
        batch = self._buffer_pool.pop() if self._buffer_pool else None
        if batch is None or batch.capacity < num_copy_ops:
            batch = self._engine.new_batch(num_copy_ops)

        op_idx, num_transfer_bytes = self._fill_ops(
            device_ptrs, cpu_spec, batch.src_ptrs, batch.dst_ptrs, batch.sizes
        )
        # Writer rotation may skip non-writer blocks, leaving op_idx below
        # the sized upper bound
        assert op_idx <= batch.capacity

        stream = (
            self._stream_pool.pop() if self._stream_pool else self._engine.new_stream()
        )

        # Stores must wait for the model to finish writing the KV they read.
        # Loads must wait for pending writes (including zeroing) to their
        # destination blocks: the scheduler leaves a block unzeroed only in
        # the step that allocates it for the load and cannot retract zeroing
        # shipped in an earlier step for a since-reallocated block; with async
        # scheduling nothing else orders that zeroing against this copy.
        stream.wait_for_compute()
        if self._transfers:
            last_transfer: Transfer = self._transfers[-1]
            # assure job will start only after the previous one completes
            stream.wait_for(last_transfer.stream)

        failed = False
        try:
            stream.submit(batch, op_idx)
        except RuntimeError:
            logger.exception(
                "KV offload %s transfer failed for job %d",
                "device->CPU" if self.device_to_cpu else "CPU->device",
                job_id,
            )
            stream.abort()
            failed = True

        transfer = Transfer(
            job_id=job_id,
            stream=stream,
            num_bytes=0 if failed else num_transfer_bytes,
            batch=batch,
            failed=failed,
        )
        self._job_transfers[job_id] = transfer
        self._transfers.append(transfer)

        # success
        return True

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers:
            transfer = self._transfers[0]
            try:
                if not transfer.stream.done():
                    break
                transfer_time = (
                    None if transfer.failed else transfer.stream.elapsed_seconds()
                )
            except RuntimeError:
                logger.exception(
                    "KV offload %s transfer failed for job %d while polling "
                    "for completion",
                    "device->CPU" if self.device_to_cpu else "CPU->device",
                    transfer.job_id,
                )
                self._transfers.popleft()
                self._job_transfers.pop(transfer.job_id, None)
                results.append(TransferResult(job_id=transfer.job_id, success=False))
                continue

            self._transfers.popleft()
            self._job_transfers.pop(transfer.job_id, None)
            if transfer.failed:
                results.append(TransferResult(job_id=transfer.job_id, success=False))
                continue

            results.append(
                TransferResult(
                    job_id=transfer.job_id,
                    success=True,
                    transfer_size=transfer.num_bytes,
                    transfer_time=transfer_time,
                )
            )
            self._stream_pool.append(transfer.stream)
            self._buffer_pool.append(transfer.batch)
        return results

    def wait(self, job_ids: set[int]):
        for job_id in job_ids:
            transfer = self._job_transfers.get(job_id)
            if transfer is None:
                continue
            try:
                transfer.stream.synchronize()
            except RuntimeError:
                logger.exception(
                    "KV offload transfer for job %d failed while waiting "
                    "for it to complete",
                    job_id,
                )
                # Recorded here: the engine need not report it again from
                # `done`, so the next poll must not report success.
                transfer.failed = True
                transfer.num_bytes = 0

    def shutdown(self) -> None:
        """Drain this direction and release its transfer-side resources."""
        sync_error: Exception | None = None
        while self._transfers:
            transfer = self._transfers[0]
            try:
                transfer.stream.synchronize()
            except Exception as e:
                logger.exception(
                    "Failed to synchronize transfer end event; "
                    "skipping %d remaining transfers",
                    len(self._transfers) - 1,
                )
                self._transfers.clear()
                sync_error = e
                break
            self._transfers.popleft()

        self._job_transfers.clear()
        self._stream_pool.clear()
        self._buffer_pool.clear()
        self.cpu_tensors.clear()
        if sync_error is not None:
            raise sync_error


# Pre-fault step, so shutdown can stop a deferred setup between steps.
_PREFAULT_STEP_BYTES = 1 << 30
# Deferred pinning registers small chunks (never less than one block row or
# worker slot) to shorten each hold of the CUDA driver lock while serving.
_DEFERRED_PIN_CHUNK_BYTES = 8 << 20


class CPUOffloadingWorker(OffloadingWorker):
    """OffloadingWorker for CPU offloading.

    Composes two SingleDirectionOffloadingHandler instances (one for each
    direction) and exposes them through the explicit submit_store /
    submit_load API.
    """

    _setup_thread: threading.Thread | None = None

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        mmap_region: SharedOffloadRegion | None = None,
        canonical_layout: bool = False,
        defer_host_setup: bool = False,
        prefault_shard: tuple[int, int] | None = None,
        pin_pace: float = 2.0,
        runtime: DeviceRuntime | None = None,
    ):
        """defer_host_setup leaves pre-faulting and pinning mmap_region to
        start_deferred_setup(); prefault_shard is then the share this worker
        pre-faults first, and pin_pace paces its pinning (see pin_mmap_region)."""
        assert not canonical_layout or mmap_region is not None
        self._runtime = runtime if runtime is not None else get_device_runtime()
        # The caller owns mmap_region until this constructor returns. After a
        # successful construction, the worker is the sole owner and releases
        # it after both transfer directions have stopped.
        self._mmap_region = mmap_region
        pin_memory = PIN_MEMORY
        self._pin_memory = pin_memory
        self._worker_slot_only = not canonical_layout
        self._defer_host_setup = defer_host_setup and mmap_region is not None
        self._prefault_shard = prefault_shard
        self._pin_pace = pin_pace
        self._setup_stop = threading.Event()
        self._ready = threading.Event()
        if self._defer_host_setup:
            self._device = torch.accelerator.current_device_index()
        else:
            self._ready.set()
        logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))
        canonical_bytes_per_block = (
            _canonical_block_sizes(kv_caches.group_data_refs, len(kv_caches.tensors))
            if canonical_layout
            else None
        )

        cpu_tensors: list[torch.Tensor] = []
        for t_idx, kv_cache_tensor in enumerate(kv_caches.tensors):
            device_page_size_bytes = kv_cache_tensor.page_size_bytes
            cpu_page_size_bytes = device_page_size_bytes * blocks_per_chunk

            if canonical_bytes_per_block is not None:
                assert mmap_region is not None
                cpu_tensor = mmap_region.create_next_canonical_view(
                    canonical_bytes_per_block[t_idx] * blocks_per_chunk
                )
            elif mmap_region is not None:
                cpu_tensor = mmap_region.create_next_worker_view(cpu_page_size_bytes)
            else:
                t0 = time.monotonic()
                cpu_tensor = torch.zeros(
                    (num_cpu_chunks, cpu_page_size_bytes),
                    dtype=torch.int8,
                    device="cpu",
                    pin_memory=pin_memory,
                )
                logger.debug(
                    "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",
                    num_cpu_chunks,
                    cpu_page_size_bytes,
                    num_cpu_chunks * cpu_page_size_bytes / 1e9,
                    time.monotonic() - t0,
                )

            cpu_tensors.append(cpu_tensor)

        # Pin after views are created so layer-major multi-chunk registration
        # knows every tensor slab's block boundaries.
        if mmap_region is not None and pin_memory and not self._defer_host_setup:
            pin_mmap_region(mmap_region, worker_slot_only=not canonical_layout)
        # A deferred region is pinned before is_ready(), or never used.
        host_memory_is_pinned = pin_memory and (
            mmap_region is None or mmap_region.is_pinned or self._defer_host_setup
        )

        page_sizes = [
            r.page_size_bytes for refs in kv_caches.group_data_refs for r in refs
        ]
        pin_addresses = (
            mmap_region.pinned_addresses if mmap_region is not None else None
        )

        def make_handler(device_to_cpu: bool) -> SingleDirectionOffloadingHandler:
            return SingleDirectionOffloadingHandler(
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                layer_refs_per_group=kv_caches.group_data_refs,
                device_to_cpu=device_to_cpu,
                canonical_layout=canonical_layout,
                engine=self._runtime.create_copy_engine(
                    device_to_cpu=device_to_cpu,
                    host_memory_is_pinned=host_memory_is_pinned,
                    page_sizes=page_sizes,
                ),
                pin_addresses=pin_addresses,
            )

        self._store_handler = make_handler(device_to_cpu=True)
        self._load_handler = make_handler(device_to_cpu=False)
        # Own stream, so expedited loads do not queue behind regular loads.
        self._expedited_load_handler = make_handler(device_to_cpu=False)

    def start_deferred_setup(self) -> None:
        if self._defer_host_setup and self._setup_thread is None:
            self._setup_thread = threading.Thread(
                target=self._host_setup, name="vllm_offload_host_setup", daemon=True
            )
            self._setup_thread.start()

    def is_ready(self) -> bool:
        return self._ready.is_set()

    def _host_setup(self) -> None:
        region = self._mmap_region
        assert region is not None
        t0 = time.monotonic()
        try:
            torch.accelerator.set_device_index(self._device)
            self._runtime.relax_stream_capture()
            for offset, length in region.prefault_ranges(self._prefault_shard):
                for start in range(offset, offset + length, _PREFAULT_STEP_BYTES):
                    if self._setup_stop.is_set():
                        return
                    end = min(start + _PREFAULT_STEP_BYTES, offset + length)
                    region.prefault(start, end - start)
            t1 = time.monotonic()
            if self._pin_memory:
                pin_mmap_region(
                    region,
                    worker_slot_only=self._worker_slot_only,
                    should_stop=self._setup_stop.is_set,
                    max_chunk_bytes=_DEFERRED_PIN_CHUNK_BYTES,
                    pace=self._pin_pace,
                )
                if not region.is_pinned:
                    if not self._setup_stop.is_set():
                        logger.error(
                            "Pinning the CPU offload region failed; "
                            "offloading stays off"
                        )
                    return
        except Exception:
            logger.exception("CPU offload setup failed; offloading stays off")
            return
        logger.info(
            "CPU offload region set up in the background: pre-fault %.1f s, pin %.1f s",
            t1 - t0,
            time.monotonic() - t1,
        )
        self._ready.set()

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        """Async device -> CPU."""
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)
        return self._store_handler.transfer_async(job_id, device_ptrs, dst_spec)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        """Async CPU -> device."""
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        handler = self._expedited_load_handler if expedited else self._load_handler
        return handler.transfer_async(job_id, device_ptrs, src_spec)

    def get_finished(self) -> list[TransferResult]:
        return (
            self._store_handler.get_finished()
            + self._load_handler.get_finished()
            + self._expedited_load_handler.get_finished()
        )

    def wait(self, job_ids: set[int]) -> None:
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)
        self._expedited_load_handler.wait(job_ids)

    def shutdown(self) -> None:
        # The region must outlive the setup thread that touches it.
        if self._setup_thread is not None:
            self._setup_stop.set()
            self._setup_thread.join()
        handler_failed = False
        fatal: Exception | None = None
        try:
            self._store_handler.shutdown()
        except Exception as e:
            logger.exception("Failed to shut down store offloading handler")
            handler_failed = True
            if not isinstance(e, RuntimeError):
                fatal = fatal or e

        for handler in (self._load_handler, self._expedited_load_handler):
            try:
                handler.shutdown()
            except Exception as e:
                logger.exception("Failed to shut down load offloading handler")
                handler_failed = True
                if not isinstance(e, RuntimeError):
                    fatal = fatal or e

        if self._mmap_region is not None:
            if handler_failed:
                try:
                    torch.accelerator.synchronize()
                except Exception:
                    logger.warning(
                        "Device sync before mmap cleanup failed; "
                        "proceeding with cleanup anyway",
                        exc_info=True,
                    )
            if fatal is None:
                self._mmap_region.cleanup()
                self._mmap_region = None

        if fatal is not None:
            # A mechanism that gave up on a transfer may still touch host
            # memory, so the region stays mapped and the error is not
            # swallowed (see `CopyStream`'s error contract).
            logger.error("CPU offload shutdown could not quiesce a transfer")
            raise fatal
