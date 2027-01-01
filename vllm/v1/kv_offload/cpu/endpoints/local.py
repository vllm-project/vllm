# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rows in this process's host memory: the shared region's view, or private
pinned tensors when there is no region."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.cpu.common import GroupSlotLayout
from vllm.v1.kv_offload.cpu.endpoints.base import CPUEndpoint
from vllm.v1.kv_offload.cpu.engines.base import CopyEngine
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

logger = init_logger(__name__)

# Pre-fault step, so shutdown can stop a deferred setup between steps.
_PREFAULT_STEP_BYTES = 1 << 30
# Deferred pinning registers small chunks (never less than one block row or
# worker slot) to shorten each hold of the CUDA driver lock while serving.
_DEFERRED_PIN_CHUNK_BYTES = 8 << 20

# Bound registration size to avoid driver limits on large host allocations.
MAX_HOST_REGISTER_CHUNK_BYTES = 64 * 1024**3
# Amortize per-call overhead with the bytes not registered in each row.
MIN_HOST_REGISTER_SAVED_BYTES = 3 * 1024**2


def _should_pin_worker_slots(
    region: SharedOffloadRegion, worker_slot_only: bool
) -> tuple[bool, str | None]:
    """Return `(pin_worker_slots, full_region_reason)` for `region`."""
    stride, slot, page = region._row_stride, region.cpu_page_size, region.page_size
    min_savings = max(page, MIN_HOST_REGISTER_SAVED_BYTES)
    if region.layer_major and region.rank is not None:
        worker_pin_bytes = sum(length for _, length in region.iter_worker_slot_ranges())
        saved_bytes = region.total_size_bytes - worker_pin_bytes
    else:
        saved_bytes = stride - slot
    if worker_slot_only and region.rank is not None and saved_bytes >= min_savings:
        return True, None
    reason = (
        "whole-region layout requested"
        if not worker_slot_only
        else "no worker rank"
        if region.rank is None
        else f"less than {min_savings} bytes saved"
        if region.layer_major
        else f"less than {min_savings} bytes saved per row"
    )
    return False, reason


def _iter_pin_ranges(
    region: SharedOffloadRegion,
    *,
    pin_worker_slots: bool,
    max_chunk_bytes: int,
) -> Iterator[tuple[int, int]]:
    """Yield `(offset, length)` host-registration chunks for `region`."""
    if region.layer_major:
        return region.iter_layer_major_pin_ranges(
            max_chunk_bytes, worker_slot_only=pin_worker_slots
        )
    if pin_worker_slots:
        # Round each slot out to pages; the worker's next slot is a page away.
        return region.iter_worker_slot_ranges()
    stride = region._row_stride
    total_size = region.total_size_bytes
    rows_per_chunk = max(max_chunk_bytes // stride, 1)
    chunk_size = rows_per_chunk * stride
    return (
        (offset, min(chunk_size, total_size - offset))
        for offset in range(0, total_size, chunk_size)
    )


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
    base = region._base
    assert base is not None
    base_ptr = base.data_ptr()
    total_size = region.total_size_bytes
    # Chunks end on block-row boundaries, which are page aligned, so neither the
    # driver's page rounding nor any single block transfer straddles two
    # registrations.
    max_chunk_bytes = max_chunk_bytes or MAX_HOST_REGISTER_CHUNK_BYTES
    pin_worker_slots, reason = _should_pin_worker_slots(region, worker_slot_only)
    if not pin_worker_slots:
        logger.info(
            "Registering full CPU offload region rank=%s (row=%d, slot=%d bytes): %s",
            rank,
            region._row_stride,
            region.cpu_page_size,
            reason,
        )
    ranges = _iter_pin_ranges(
        region, pin_worker_slots=pin_worker_slots, max_chunk_bytes=max_chunk_bytes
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


class LocalCPUEndpoint(CPUEndpoint):
    """Rows in this worker's own host memory: its view of the shared region, or
    private pinned tensors when there is no region."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        mmap_region: SharedOffloadRegion | None = None,
        canonical_slots: tuple[tuple[int, int], ...] = (),
        defer_host_setup: bool = False,
        prefault_shard: tuple[int, int] | None = None,
        pin_pace: float = 2.0,
        runtime: DeviceRuntime | None = None,
        groups: tuple[OffloadingGroupConfig, ...] = (),
        rank: int = 0,
        slot_layouts: Mapping[int, GroupSlotLayout] | None = None,
    ):
        """Non-empty canonical_slots, the canonical `(offset, size)` bytes per
        block of each slot of a row, selects the canonical layout: rows of
        mmap_region are sliced per slot instead of per device tensor.
        defer_host_setup leaves pre-faulting and pinning mmap_region to
        start(); prefault_shard is then the share this worker pre-faults first,
        and pin_pace paces its pinning (see pin_mmap_region)."""
        canonical_layout = bool(canonical_slots)
        self._mmap_region = mmap_region
        self._blocks_per_chunk = blocks_per_chunk
        self._rank = rank
        self._pin_memory = PIN_MEMORY
        self._canonical_layout = canonical_layout
        self._worker_slot_only = not canonical_layout
        self._defer_host_setup = defer_host_setup and mmap_region is not None
        self._deferred_pin_chunk_bytes = _DEFERRED_PIN_CHUNK_BYTES
        self._prefault_shard = prefault_shard
        self._pin_pace = pin_pace
        self._setup_stop = threading.Event()
        self._ready = threading.Event()
        self._setup_thread: threading.Thread | None = None
        self._cpu_tensors: list[torch.Tensor] = []
        self._cpu_rows: list[TensorRows] = []
        self._registration_boundaries: tuple[int, ...] = ()
        try:
            assert not canonical_layout or mmap_region is not None
            self._runtime = runtime if runtime is not None else get_device_runtime()
            if self._defer_host_setup:
                self._device = torch.accelerator.current_device_index()
            else:
                self._ready.set()
            cpu_refs = kv_caches.group_data_refs
            if canonical_layout:
                assert mmap_region is not None
                self._cpu_tensors = [
                    mmap_region.create_canonical_view(
                        offset * blocks_per_chunk, size * blocks_per_chunk
                    )
                    for offset, size in canonical_slots
                ]
            else:
                logger.info(
                    "Allocating %d CPU tensors...",
                    sum(map(len, kv_caches.group_data_refs))
                    if groups
                    else len(kv_caches.tensors),
                )
                if groups:
                    # Groups can share a device tensor but need different CPU offsets.
                    assert mmap_region is not None
                    assert len(groups) == len(cpu_refs)
                    assert slot_layouts is not None
                    cpu_refs = []
                    for group, refs in zip(groups, kv_caches.group_data_refs):
                        assert (
                            sum(r.page_size_bytes for r in refs)
                            == group.kv_bytes_per_block
                        )
                        offset = slot_layouts[group.group_id].rank_offsets[rank]
                        group_refs = []
                        for ref in refs:
                            group_refs.append(
                                replace(ref, tensor_idx=len(self._cpu_tensors))
                            )
                            self._cpu_tensors.append(
                                mmap_region.create_next_worker_view(
                                    ref.page_size_bytes * blocks_per_chunk,
                                    offset=offset,
                                )
                            )
                            offset += ref.page_size_bytes * blocks_per_chunk
                        cpu_refs.append(group_refs)
                for kv_cache_tensor in kv_caches.tensors if not groups else ():
                    cpu_page_size_bytes = (
                        kv_cache_tensor.page_size_bytes * blocks_per_chunk
                    )
                    if mmap_region is not None:
                        cpu_tensor = mmap_region.create_next_worker_view(
                            cpu_page_size_bytes
                        )
                    else:
                        t0 = time.monotonic()
                        cpu_tensor = torch.zeros(
                            (num_cpu_chunks, cpu_page_size_bytes),
                            dtype=torch.int8,
                            device="cpu",
                            pin_memory=self._pin_memory,
                        )
                        logger.debug(
                            "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",
                            num_cpu_chunks,
                            cpu_page_size_bytes,
                            num_cpu_chunks * cpu_page_size_bytes / 1e9,
                            time.monotonic() - t0,
                        )
                    self._cpu_tensors.append(cpu_tensor)
            # Pin after views are created so layer-major multi-chunk
            # registration knows every tensor slab's block boundaries.
            if (
                mmap_region is not None
                and self._pin_memory
                and not self._defer_host_setup
            ):
                pin_mmap_region(mmap_region, worker_slot_only=not canonical_layout)
            # A deferred region is pinned before is_ready(), or never used.
            self._host_memory_is_pinned = self._pin_memory and (
                mmap_region is None or mmap_region.is_pinned or self._defer_host_setup
            )
            self._registration_boundaries = self._compute_registration_boundaries()
            self._layer_refs = cpu_refs
            self._store_layer_refs = (
                [
                    [] if group.replicated_layout and rank != 0 else refs
                    for group, refs in zip(groups, cpu_refs)
                ]
                if groups
                else cpu_refs
            )
            self._cpu_rows = [TensorRows.of(t) for t in self._cpu_tensors]
            self._page_sizes = [
                r.page_size_bytes for refs in kv_caches.group_data_refs for r in refs
            ]
        except Exception:
            self.abort_startup_cleanup()
            raise

    @property
    def cpu_rows(self) -> list[TensorRows]:
        return list(self._cpu_rows)

    @property
    def canonical_layout(self) -> bool:
        return self._canonical_layout

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def blocks_per_chunk(self) -> int:
        return self._blocks_per_chunk

    @property
    def layer_refs_per_group(self) -> list[list[CanonicalKVCacheRef]]:
        return self._layer_refs

    @property
    def store_layer_refs_per_group(self) -> list[list[CanonicalKVCacheRef]]:
        return self._store_layer_refs

    @property
    def registration_boundaries(self) -> tuple[int, ...]:
        return self._registration_boundaries

    def _compute_registration_boundaries(self) -> tuple[int, ...]:
        """Compute immutable sorted interior host-registration boundaries."""
        region = self._mmap_region
        if region is None or not self._pin_memory:
            return ()
        if not self._defer_host_setup:
            if not region.is_pinned or len(region.pinned_addresses) <= 1:
                return ()
            return tuple(sorted(region.pinned_addresses)[1:])
        # Deferred setup registers the exact same planned ranges before
        # is_ready() flips true (or never flips true if pinning fails).
        pin_worker_slots, _ = _should_pin_worker_slots(region, self._worker_slot_only)
        if not region.layer_major and pin_worker_slots:
            # Chunk-major per-row pinning strictly separates chunk rows, so
            # coalesced runs stay within a single row and cannot cross cuts.
            return ()
        base_ptr = region.base_tensor.data_ptr()
        addrs = sorted(
            base_ptr + offset
            for offset, _ in _iter_pin_ranges(
                region,
                pin_worker_slots=pin_worker_slots,
                max_chunk_bytes=self._deferred_pin_chunk_bytes,
            )
        )
        return tuple(addrs[1:])

    def create_engine(self, device_to_cpu: bool) -> CopyEngine:
        return self._runtime.create_copy_engine(
            device_to_cpu=device_to_cpu,
            host_memory_is_pinned=self._host_memory_is_pinned,
            page_sizes=self._page_sizes,
        )

    def start(self) -> None:
        if self._defer_host_setup and self._setup_thread is None:
            self._setup_thread = threading.Thread(
                target=self._host_setup, name="vllm_offload_host_setup", daemon=True
            )
            self._setup_thread.start()

    def is_ready(self) -> bool:
        return self._ready.is_set()

    def stop(self) -> None:
        if self._setup_thread is not None:
            self._setup_stop.set()
            self._setup_thread.join()

    def _release_rows(self) -> None:
        # Deferred setup must stop before the rows it touches are released.
        self.stop()
        # Views must be released before the region they map.
        self._cpu_rows.clear()
        self._cpu_tensors.clear()

    def cleanup(self) -> None:
        self._release_rows()
        if self._mmap_region is not None:
            self._mmap_region.cleanup()
            self._mmap_region = None

    def abort_startup_cleanup(self) -> None:
        """Drop the rows and remove a region from failed startup."""
        self._release_rows()
        if self._mmap_region is not None:
            self._mmap_region.abort_startup_cleanup()
            self._mmap_region = None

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
                    max_chunk_bytes=self._deferred_pin_chunk_bytes,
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
