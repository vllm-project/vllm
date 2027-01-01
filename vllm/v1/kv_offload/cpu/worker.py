# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Platform-independent CPU offloading worker.

Copy planning and transfer queues live here. The rows a transfer addresses and
the copy mechanisms come from a `CPUEndpoint`; device selection stays behind
the endpoint's runtime, the endpoint owns pinned host allocation, and
`shutdown()` synchronizes the device once before releasing the endpoint.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalPageMapping,
    CopyRun,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.coalesce import fill_direct_group
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.engines.base import (
    CopyBatch,
    CopyEngine,
    CopyShutdownError,
    CopyStream,
)
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

if TYPE_CHECKING:
    from vllm.v1.kv_offload.cpu.endpoints.base import CPUEndpoint

logger = init_logger(__name__)


class CopyPlan(NamedTuple):
    """Precomputed fragment-copy template for one data ref under the canonical
    CPU layout, unrolled from the ref's mapped runs. Offsets are relative to
    the per-block base pointers on each side."""

    frag_offsets_src: np.ndarray
    frag_offsets_dst: np.ndarray
    frag_sizes: np.ndarray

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
    )


class _CanonicalPlanRun(NamedTuple):
    """Contiguous slice of layer refs sharing a CopyPlan and writer rotation."""

    start: int
    stop: int
    plan: CopyPlan
    writer_mapping: CanonicalPageMapping | None
    bytes_per_block: int


def _build_canonical_plan_runs(
    layer_refs: list[CanonicalKVCacheRef],
    device_to_cpu: bool,
) -> list[_CanonicalPlanRun]:
    """Group adjacent layer refs with identical mapped runs and writer rotation
    into contiguous runs so `_fill_canonical_ops` can broadcast across layers.
    """
    runs: list[_CanonicalPlanRun] = []
    prev_key: tuple[tuple[CopyRun, ...], tuple[int, int] | None] | None = None
    for idx, ref in enumerate(layer_refs):
        mapping = ref.mapping
        assert mapping is not None
        if not any(r.num_fragments > 0 for r in mapping.runs):
            # Break the run so empty-plan refs are never included in a slice.
            prev_key = None
            continue
        writer = mapping if device_to_cpu and mapping.num_writers > 1 else None
        key = (
            mapping.runs,
            (writer.num_writers, writer.writer_index) if writer else None,
        )
        if key == prev_key:
            runs[-1] = runs[-1]._replace(stop=idx + 1)
            continue
        plan = _build_copy_plan(ref, device_to_cpu)
        runs.append(
            _CanonicalPlanRun(idx, idx + 1, plan, writer, int(plan.frag_sizes.sum()))
        )
        prev_key = key
    return runs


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
        rank: int = 0,
        registration_boundaries: Sequence[int] = (),
        coalesce: bool = True,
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
            rank: worker index selecting this rank's CPU slot IDs.
            registration_boundaries: immutable sorted interior host-memory
                registration boundary addresses that coalesced descriptors
                must not cross.
            coalesce: if True, coalesce contiguous direct-layout runs into
                larger copy descriptors.

        """
        assert len(cpu_rows) > 0

        self.rank = rank
        self.device_to_cpu: bool = device_to_cpu
        self.layer_refs_per_group = layer_refs_per_group
        self.blocks_per_chunk = blocks_per_chunk
        self._pin_interior_bounds: np.ndarray | None = (
            # A sentinel gives every run a next boundary, even in the last range.
            np.asarray(
                [*sorted(registration_boundaries), np.iinfo(np.uint64).max],
                dtype=np.uint64,
            )
            if registration_boundaries
            else None
        )

        assert all(r.size % blocks_per_chunk == 0 for r in cpu_rows)
        rows = np.array(
            [(r.base, r.stride, r.size // blocks_per_chunk) for r in cpu_rows],
            dtype=np.uint64,
        )
        # Per group: address, row stride and page size, each of shape (refs, 1)
        self._cpu_columns = [
            rows[[ref.tensor_idx for ref in layer_refs]].T[:, :, None]
            for layer_refs in layer_refs_per_group
        ]
        # Per-group contiguous runs of layer refs sharing a canonical CopyPlan
        self._canonical_plan_runs: list[list[_CanonicalPlanRun]] | None = (
            [
                _build_canonical_plan_runs(layer_refs, device_to_cpu)
                for layer_refs in layer_refs_per_group
            ]
            if canonical_layout
            else None
        )
        self._group_max_ops_per_block: list[int] = (
            [len(layer_refs) for layer_refs in layer_refs_per_group]
            if self._canonical_plan_runs is None
            else [
                sum(run.plan.num_frags * (run.stop - run.start) for run in group_runs)
                for group_runs in self._canonical_plan_runs
            ]
        )
        self._coalesce = coalesce
        self._direct_group_bytes: list[int] = (
            []
            if canonical_layout
            else [
                sum(ref.page_size_bytes for ref in layer_refs)
                for layer_refs in layer_refs_per_group
            ]
        )

    def _estimate_max_copy_ops(self, group_sizes: Sequence[int]) -> int:
        """Upper bound on the number of copy descriptors for a transfer.

        Direct transfers may fill fewer when contiguous runs are coalesced;
        canonical transfers may fill fewer when writer rotation drops blocks
        this rank does not write."""
        return sum(
            group_size * max_ops
            for group_size, max_ops in zip(group_sizes, self._group_max_ops_per_block)
        )

    def _fill_canonical_ops(
        self,
        g_idx: int,
        src_ptrs: np.ndarray,
        dst_ptrs: np.ndarray,
        page_ids: np.ndarray,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the canonical layout:
        broadcast each homogeneous layer run through its precomputed CopyPlan,
        keeping only the blocks this rank writes.

        Returns (op_idx past the filled descriptors, bytes copied)."""
        assert self._canonical_plan_runs is not None

        num_blocks = len(page_ids)
        num_bytes = 0
        cached_writer_key: tuple[int, int] | None = None
        cached_filtered: tuple[np.ndarray, np.ndarray, int] | None = None
        for run in self._canonical_plan_runs[g_idx]:
            # 1. On store, keep only the blocks this rank is elected to write,
            #    reusing filtered pointers across runs sharing a writer rotation
            if run.writer_mapping is None:
                run_src, run_dst, num_active_blocks = src_ptrs, dst_ptrs, num_blocks
            else:
                writer_key = (
                    run.writer_mapping.num_writers,
                    run.writer_mapping.writer_index,
                )
                if writer_key != cached_writer_key:
                    writer_mask = run.writer_mapping.is_writer(page_ids)
                    num_active_blocks = int(np.count_nonzero(writer_mask))
                    if num_active_blocks == 0:
                        cached_filtered = None
                    elif num_active_blocks == num_blocks:
                        cached_filtered = (src_ptrs, dst_ptrs, num_blocks)
                    else:
                        cached_filtered = (
                            src_ptrs[:, writer_mask],
                            dst_ptrs[:, writer_mask],
                            num_active_blocks,
                        )
                    cached_writer_key = writer_key
                if cached_filtered is None:
                    continue
                run_src, run_dst, num_active_blocks = cached_filtered

            src_slice = run_src[run.start : run.stop]
            dst_slice = run_dst[run.start : run.stop]

            # 2. Expand (block base + fragment offset) across all layers in the
            #    run in (layer, block, fragment) order, writing straight into
            #    the descriptor buffers: reshaping a contiguous 1D slice is a
            #    view, so the broadcasts below allocate nothing
            num_layers = run.stop - run.start
            num_frags = run.plan.num_frags
            end_idx = op_idx + num_layers * num_active_blocks * num_frags
            shape = (num_layers, num_active_blocks, num_frags)
            np.add(
                src_slice[:, :, None],
                run.plan.frag_offsets_src,
                out=all_src[op_idx:end_idx].reshape(shape),
            )
            np.add(
                dst_slice[:, :, None],
                run.plan.frag_offsets_dst,
                out=all_dst[op_idx:end_idx].reshape(shape),
            )
            all_sizes[op_idx:end_idx].reshape(shape)[:] = run.plan.frag_sizes
            op_idx = end_idx
            num_bytes += num_layers * num_active_blocks * run.bytes_per_block
        return op_idx, num_bytes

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
        cpu_blocks = (
            cpu_spec.rank_chunk_ids[self.rank]
            if isinstance(cpu_spec, CPULoadStoreSpec)
            and cpu_spec.rank_chunk_ids is not None
            else cpu_spec.block_ids
        ).astype(np.uint64, copy=False)
        assert cpu_blocks.ndim == 1
        num_cpu_blocks = len(cpu_blocks)

        cpu_offset = 0
        op_idx = 0
        num_bytes = 0
        out_direct = (
            (all_src, all_dst, all_sizes)
            if self.device_to_cpu
            else (all_dst, all_src, all_sizes)
        )
        for g in iter_pointer_groups(device_ptrs, self.blocks_per_chunk):
            cpu_end_offset = cpu_offset + g.n_chunks
            assert cpu_end_offset <= num_cpu_blocks

            # CPU chunk of each block, and the block's page within that chunk
            if self.blocks_per_chunk == 1:
                chunk_ids = cpu_blocks[cpu_offset:cpu_end_offset]
                pages: np.ndarray | None = None
            else:
                blocks = np.arange(g.skip, g.skip + g.group_size, dtype=np.uint64)
                chunk_idxs, pages = np.divmod(blocks, self.blocks_per_chunk)
                chunk_ids = cpu_blocks[cpu_offset:cpu_end_offset][chunk_idxs]

            base, stride, page_size = self._cpu_columns[g.group_idx]
            cpu_ptrs = base + chunk_ids * stride
            if pages is not None:
                cpu_ptrs += pages * page_size
            dev_ops = slice(g.dev_ptr_offset, g.dev_ptr_offset + cpu_ptrs.size)
            dev_ptrs = device_ptrs.ptrs[dev_ops].reshape(cpu_ptrs.shape)
            if self._canonical_plan_runs is None:
                op_idx = fill_direct_group(
                    dev_ptrs,
                    cpu_ptrs,
                    device_ptrs.sizes[dev_ops],
                    self._coalesce,
                    self._pin_interior_bounds,
                    out_direct,
                    op_idx,
                )
                num_bytes += g.group_size * self._direct_group_bytes[g.group_idx]
            else:
                src, dst = (
                    (dev_ptrs, cpu_ptrs) if self.device_to_cpu else (cpu_ptrs, dev_ptrs)
                )
                # Page ids agree across ranks, so replicas take turns writing by id
                page_ids = (
                    chunk_ids
                    if pages is None
                    else chunk_ids * self.blocks_per_chunk + pages
                )
                op_idx, group_bytes = self._fill_canonical_ops(
                    g.group_idx, src, dst, page_ids, all_src, all_dst, all_sizes, op_idx
                )
                num_bytes += group_bytes
            cpu_offset = cpu_end_offset

        assert cpu_offset == num_cpu_blocks
        assert op_idx <= len(all_sizes)
        return op_idx, num_bytes


class SingleDirectionOffloadingHandler(CopyPlanner):
    """Handles transfers for a single direction, either CPU->device or
    device->CPU.
    Transfers are guaranteed to be executed in order of their submission.
    Each transfer uses a unique stream, and its stream will start
    executing only after the streams of previous transfers have finished.
    """

    def __init__(
        self,
        cpu_rows: list[TensorRows],
        blocks_per_chunk: int,
        layer_refs_per_group: list[list[CanonicalKVCacheRef]],
        device_to_cpu: bool,
        canonical_layout: bool = False,
        *,
        engine: CopyEngine,
        rank: int = 0,
        registration_boundaries: Sequence[int] = (),
    ):
        """Initialize a SingleDirectionOffloadingHandler.

        Args:
            cpu_rows: rows of each CPU KV cache tensor, one CPU chunk each.
                The caller keeps the memory they address alive.
            blocks_per_chunk: number of device blocks per CPU chunk.
            layer_refs_per_group: list of CanonicalKVCacheRef per group.
            device_to_cpu: if True, transfer from device to CPU; otherwise CPU
                to device.
            canonical_layout: if True, CPU pages use the canonical layout
                described by the refs' mappings.
            engine: copy engine for this direction.
            rank: worker index selecting this rank's CPU slot IDs.
            registration_boundaries: immutable sorted interior host-memory
                registration boundary addresses that coalesced descriptors
                must not cross.

        """
        super().__init__(
            cpu_rows,
            blocks_per_chunk,
            layer_refs_per_group,
            device_to_cpu,
            canonical_layout,
            rank=rank,
            registration_boundaries=registration_boundaries,
            coalesce=engine.supports_coalescing,
        )
        self._engine = engine

        # job_id -> transfer
        self._job_transfers: dict[int, Transfer] = {}
        # queue of transfers
        self._transfers: deque[Transfer] = deque()
        # streams available for re-use
        self._stream_pool: list[CopyStream] = []
        # descriptor batches available for re-use
        self._buffer_pool: list[CopyBatch] = []
        # A non-RuntimeError from the mechanism is fatal: the transfers it
        # touched may still land, so the direction stops taking work and the
        # error is re-raised on shutdown with the memory kept alive.
        self._fatal: Exception | None = None
        # Transfers whose memory is quarantined after a fatal error. Their
        # streams and batches must stay alive until the process exits.
        self._quarantined: list[Transfer] = []

    @property
    def _direction_name(self) -> str:
        return "device->CPU" if self.device_to_cpu else "CPU->device"

    def _mark_fatal(self, error: Exception) -> None:
        self._fatal = self._fatal or error

    def transfer_async(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: BlockIDsLoadStoreSpec,
    ) -> bool:
        if self._fatal is not None:
            return False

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
                self._direction_name,
                job_id,
            )
            stream.abort()
            failed = True
        except Exception as e:
            logger.exception(
                "KV offload %s direction failed for job %d; disabling it",
                self._direction_name,
                job_id,
            )
            self._mark_fatal(e)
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
        # A fatal load may still write device blocks. Completing it would let
        # the scheduler reuse them, so the direction is terminal instead.
        if self._fatal is not None and not self.device_to_cpu:
            raise self._fatal
        results: list[TransferResult] = []
        while self._transfers:
            transfer = self._transfers[0]
            if self._fatal is not None:
                if not self.device_to_cpu:
                    raise self._fatal
                # Report the job so the scheduler drains it, but hold its memory:
                # the copy may still land after the mechanism gave up.
                self._transfers.popleft()
                self._job_transfers.pop(transfer.job_id, None)
                self._quarantined.append(transfer)
                results.append(
                    TransferResult(job_id=transfer.job_id, success=False, fatal=True)
                )
                continue
            try:
                if not transfer.stream.done():
                    break
            except RuntimeError:
                logger.exception(
                    "KV offload %s transfer failed for job %d while polling "
                    "for completion",
                    self._direction_name,
                    transfer.job_id,
                )
                self._transfers.popleft()
                self._job_transfers.pop(transfer.job_id, None)
                results.append(TransferResult(job_id=transfer.job_id, success=False))
                continue
            except Exception as e:
                logger.exception(
                    "KV offload %s transfer for job %d failed while polling; "
                    "disabling it",
                    self._direction_name,
                    transfer.job_id,
                )
                self._mark_fatal(e)
                continue

            self._transfers.popleft()
            self._job_transfers.pop(transfer.job_id, None)
            if transfer.failed:
                results.append(TransferResult(job_id=transfer.job_id, success=False))
                continue

            # The transfer time only feeds metrics; never fail a transfer on it.
            transfer_time = None
            try:
                transfer_time = transfer.stream.elapsed_seconds()
            except RuntimeError:
                logger.debug("KV offload transfer timing unavailable", exc_info=True)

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
        matched = False
        for job_id in job_ids:
            transfer = self._job_transfers.get(job_id)
            if transfer is None:
                continue
            matched = True
            if self._fatal is not None:
                transfer.failed = True
                transfer.num_bytes = 0
                continue
            try:
                transfer.stream.synchronize()
            except RuntimeError:
                logger.exception(
                    "KV offload %s transfer for job %d failed while waiting "
                    "for it to complete",
                    self._direction_name,
                    job_id,
                )
                # Recorded here: the engine need not report it again from
                # `done`, so the next poll must not report success.
                transfer.failed = True
                transfer.num_bytes = 0
            except Exception as e:
                logger.exception(
                    "KV offload %s direction failed while waiting for job %d; "
                    "disabling it",
                    self._direction_name,
                    job_id,
                )
                self._mark_fatal(e)
                transfer.failed = True
                transfer.num_bytes = 0
        # A fatal load must fail its wait before the request runs on unloaded
        # KV. A fatal store only loses cache data, so its jobs drain instead.
        if matched and self._fatal is not None and not self.device_to_cpu:
            raise self._fatal

    def make_compute_wait(self, job_ids: set[int]) -> None:
        """Make the compute stream wait for this handler's newest job.

        Every transfer waits for the previous one on the same stream (see
        `transfer_async`), so the newest job in job_ids implies the end of
        the rest. A backend that runs transfers out of submission order
        cannot rely on this.
        """
        if self._fatal is not None:
            for transfer in reversed(self._transfers):
                if transfer.job_id in job_ids:
                    transfer.failed = True
                    transfer.num_bytes = 0
                    return
            return
        for transfer in reversed(self._transfers):
            if transfer.job_id in job_ids:
                try:
                    transfer.stream.make_compute_wait()
                except Exception:
                    logger.exception(
                        "KV offload %s compute wait failed for job %d; "
                        "waiting on the host",
                        self._direction_name,
                        transfer.job_id,
                    )
                    self.wait(job_ids)
                return

    def shutdown(self) -> None:
        """Drain this direction and release its transfer-side resources."""
        if self._fatal is not None:
            raise self._fatal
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
                if isinstance(e, RuntimeError):
                    # The remaining transfers may still touch the rows.
                    sync_error = e
                else:
                    self._fatal = e
                break
            self._transfers.popleft()

        if self._fatal is not None:
            raise self._fatal
        if sync_error is not None:
            raise CopyShutdownError(
                "copy direction could not be quiesced; keeping its memory"
            ) from sync_error
        self._job_transfers.clear()
        self._stream_pool.clear()
        self._buffer_pool.clear()
        self._engine.close()


class CPUOffloadingWorker(OffloadingWorker):
    """OffloadingWorker for CPU offloading.

    Composes two SingleDirectionOffloadingHandler instances (one for each
    direction) and exposes them through the explicit submit_store /
    submit_load API.
    """

    def __init__(self, endpoint: "CPUEndpoint"):
        self._endpoint = endpoint
        canonical_layout = endpoint.canonical_layout
        cpu_rows = endpoint.cpu_rows
        blocks_per_chunk = endpoint.blocks_per_chunk
        registration_boundaries = endpoint.registration_boundaries

        def make_handler(device_to_cpu: bool) -> SingleDirectionOffloadingHandler:
            return SingleDirectionOffloadingHandler(
                cpu_rows=cpu_rows,
                blocks_per_chunk=blocks_per_chunk,
                layer_refs_per_group=(
                    endpoint.store_layer_refs_per_group
                    if device_to_cpu
                    else endpoint.layer_refs_per_group
                ),
                device_to_cpu=device_to_cpu,
                canonical_layout=canonical_layout,
                rank=endpoint.rank,
                engine=endpoint.create_engine(device_to_cpu),
                registration_boundaries=registration_boundaries,
            )

        self._store_handler = make_handler(device_to_cpu=True)
        self._load_handler = make_handler(device_to_cpu=False)
        # Own stream, so expedited loads do not queue behind regular loads.
        self._expedited_load_handler = make_handler(device_to_cpu=False)

    def start_deferred_setup(self) -> None:
        self._endpoint.start()

    def is_ready(self) -> bool:
        return self._endpoint.is_ready()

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

    def make_compute_wait(self, job_ids: set[int]) -> None:
        self._store_handler.make_compute_wait(job_ids)
        self._load_handler.make_compute_wait(job_ids)
        self._expedited_load_handler.make_compute_wait(job_ids)

    def shutdown(self) -> None:
        # Host setup must finish before the rows it touches are released.
        self._endpoint.stop()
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

        if handler_failed:
            try:
                torch.accelerator.synchronize()
            except Exception:
                logger.warning(
                    "Device sync before CPU offload cleanup failed; "
                    "proceeding with cleanup anyway",
                    exc_info=True,
                )
        if fatal is None:
            self._endpoint.cleanup()

        if fatal is not None:
            # A mechanism that gave up on a transfer may still touch host
            # memory, so the endpoint stays alive and the error is not
            # swallowed (see `CopyStream`'s error contract).
            logger.error("CPU offload shutdown could not quiesce a transfer")
            raise fatal
