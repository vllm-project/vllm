# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Platform-independent CPU offloading worker.

Copy planning and transfer queues live here. The rows a transfer addresses and
the copy mechanisms come from a `CPUEndpoint`; device selection stays behind
the endpoint's runtime, the endpoint owns pinned host allocation, and
`shutdown()` synchronizes the device once before releasing the endpoint.
"""

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalPageMapping,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    StoreJob,
    TransferResult,
)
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

_MAX_STORE_OPS = 1024
_MAX_STORE_BYTES = 64 << 20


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


@dataclass(slots=True, eq=False)
class Transfer:
    job_bytes: dict[int, int]
    stream: CopyStream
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

        """
        assert len(cpu_rows) > 0

        self.rank = rank
        self.cpu_rows = cpu_rows
        self.device_to_cpu: bool = device_to_cpu
        self.layer_refs_per_group = layer_refs_per_group
        self.blocks_per_chunk = blocks_per_chunk

        # Per (group, ref) static copy plans for the canonical layout
        self._canonical_copy_plans: list[list[CopyPlan]] | None = (
            [
                [_build_copy_plan(ref, device_to_cpu) for ref in layer_refs]
                for layer_refs in layer_refs_per_group
            ]
            if canonical_layout
            else None
        )
        if self._canonical_copy_plans is None:
            self._ops_per_block = [len(refs) for refs in layer_refs_per_group]
            self._bytes_per_block = [
                sum(ref.page_size_bytes for ref in refs)
                for refs in layer_refs_per_group
            ]
        else:
            self._ops_per_block = [
                sum(p.num_frags for p in plans) for plans in self._canonical_copy_plans
            ]
            self._bytes_per_block = [
                sum(p.total_bytes for p in plans)
                for plans in self._canonical_copy_plans
            ]
        self._fill_group_ops = (
            self._fill_canonical_ops if canonical_layout else self._fill_direct_ops
        )
        # Reusable per-block base-pointer scratch for the canonical fill,
        # sized to the largest possible group (grown on demand)
        num_scratch_blocks = cpu_rows[0].num_rows if canonical_layout else 0
        self._scratch_bases_cpu = np.empty(num_scratch_blocks, dtype=np.uint64)

    def _estimate_max_copy_ops(self, group_sizes: Sequence[int]) -> int:
        """Upper bound on the number of copy descriptors for a transfer.

        Exact for the direct layout. The canonical path may fill fewer:
        writer rotation later drops the blocks this rank does not write."""
        return sum(n * ops for n, ops in zip(group_sizes, self._ops_per_block))

    def _fill_direct_ops(
        self,
        g_idx: int,
        device_ptrs: np.ndarray,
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
        layout: one whole-page copy per (block, ref).

        Returns (op_idx past the filled descriptors, bytes added)."""
        num_bytes = 0
        for d, data_ref in enumerate(self.layer_refs_per_group[g_idx]):
            t_idx = data_ref.tensor_idx
            end_idx = op_idx + group_size

            ptr_start = dev_ptr_offset + d * group_size
            dev_ptrs = device_ptrs[ptr_start : ptr_start + group_size]
            dev_out, cpu_out = (
                (all_src, all_dst) if self.device_to_cpu else (all_dst, all_src)
            )
            dev_out[op_idx:end_idx] = dev_ptrs
            compute_sub_block_ptrs(
                cpu_block_ids,
                self.blocks_per_chunk,
                cpu_out[op_idx:end_idx],
                self.cpu_rows[t_idx],
                skip_count=cpu_skip_count,
            )
            all_sizes[op_idx:end_idx] = data_ref.page_size_bytes
            num_bytes += group_size * data_ref.page_size_bytes
            op_idx = end_idx
        return op_idx, num_bytes

    def _fill_canonical_ops(
        self,
        g_idx: int,
        device_ptrs: np.ndarray,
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
            dev_bases = device_ptrs[ptr_start : ptr_start + group_size]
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
        cpu_blocks = (
            cpu_spec.rank_chunk_ids[self.rank]
            if isinstance(cpu_spec, CPULoadStoreSpec)
            and cpu_spec.rank_chunk_ids is not None
            else cpu_spec.block_ids
        )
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
                device_ptrs=device_ptrs.ptrs,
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
        cpu_rows: list[TensorRows],
        blocks_per_chunk: int,
        layer_refs_per_group: list[list[CanonicalKVCacheRef]],
        device_to_cpu: bool,
        canonical_layout: bool = False,
        *,
        engine: CopyEngine,
        rank: int = 0,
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

        """
        super().__init__(
            cpu_rows,
            blocks_per_chunk,
            layer_refs_per_group,
            device_to_cpu,
            canonical_layout,
            rank,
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

        batch = self._get_batch(
            self._estimate_max_copy_ops(device_ptrs.group_block_counts)
        )
        num_ops, num_bytes = self._fill_ops(
            device_ptrs, cpu_spec, batch.src_ptrs, batch.dst_ptrs, batch.sizes
        )
        self._submit_batch(batch, num_ops, {job_id: num_bytes})
        return True

    def _get_batch(self, capacity: int) -> CopyBatch:
        if self._buffer_pool:
            batch = self._buffer_pool.pop()
            if batch.capacity >= capacity:
                return batch
        return self._engine.new_batch(capacity)

    def submit_stores(self, jobs: Iterable[StoreJob]) -> list[int]:
        """Submit bounded batches of independent stores without splitting jobs."""
        rejected: list[int] = []
        pending: list[StoreJob] = []
        num_ops = num_bytes = 0
        for job in jobs:
            counts = job.device_ptrs.group_block_counts
            ops = self._estimate_max_copy_ops(counts)
            size = sum(n * b for n, b in zip(counts, self._bytes_per_block))
            if pending and (
                num_ops + ops > _MAX_STORE_OPS or num_bytes + size > _MAX_STORE_BYTES
            ):
                self._store_batch(pending, num_ops)
                pending = []
                num_ops = num_bytes = 0
            if self._fatal is not None:
                rejected.append(job.job_id)
                continue
            pending.append(job)
            num_ops += ops
            num_bytes += size
        if pending:
            self._store_batch(pending, num_ops)
        return rejected

    def _store_batch(self, jobs: list[StoreJob], capacity: int) -> None:
        batch = self._get_batch(capacity)
        job_bytes: dict[int, int] = {}
        if (
            len(jobs) > 1
            and self._canonical_copy_plans is None
            and self.blocks_per_chunk == 1
            and len(self.layer_refs_per_group) == 1
        ):
            refs = len(self.layer_refs_per_group[0])
            ptrs: list[np.ndarray] = []
            chunks: list[np.ndarray] = []
            for job_id, device, cpu in jobs:
                assert isinstance(cpu, BlockIDsLoadStoreSpec)
                (count,) = device.group_block_counts
                assert len(cpu.block_ids) == count
                ptrs.append(device.ptrs.reshape(refs, count))
                chunks.append(cpu.block_ids)
                job_bytes[job_id] = count * self._bytes_per_block[0]
            blocks = np.concatenate(chunks)
            num_ops, _ = self._fill_direct_ops(
                0,
                device_ptrs=np.concatenate(ptrs, axis=1).ravel(),
                dev_ptr_offset=0,
                cpu_block_ids=blocks,
                group_size=len(blocks),
                cpu_skip_count=0,
                all_src=batch.src_ptrs,
                all_dst=batch.dst_ptrs,
                all_sizes=batch.sizes,
                op_idx=0,
            )
        else:
            num_ops = 0
            for job_id, device, cpu in jobs:
                assert isinstance(cpu, BlockIDsLoadStoreSpec)
                count, job_bytes[job_id] = self._fill_ops(
                    device,
                    cpu,
                    batch.src_ptrs[num_ops:],
                    batch.dst_ptrs[num_ops:],
                    batch.sizes[num_ops:],
                )
                num_ops += count
        self._submit_batch(batch, num_ops, job_bytes)

    def _submit_batch(
        self, batch: CopyBatch, num_ops: int, job_bytes: dict[int, int]
    ) -> None:
        assert num_ops <= batch.capacity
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
            stream.wait_for(self._transfers[-1].stream)

        transfer = Transfer(job_bytes, stream, batch)
        for job_id in job_bytes:
            self._job_transfers[job_id] = transfer
        self._transfers.append(transfer)
        try:
            stream.submit(batch, num_ops)
        except RuntimeError:
            logger.exception(
                "KV offload %s submit failed for jobs %s",
                self._direction_name,
                list(job_bytes),
            )
            transfer.failed = True
            try:
                stream.abort()
            except Exception as e:
                fatal = CopyShutdownError("copy stream could not be aborted")
                fatal.__cause__ = e
                self._mark_fatal(fatal)
                raise
        except Exception as e:
            logger.exception(
                "KV offload %s submit failed for jobs %s; disabling it",
                self._direction_name,
                list(job_bytes),
            )
            transfer.failed = True
            self._mark_fatal(e)

    def get_finished(self) -> list[TransferResult]:
        if self._fatal is not None and not self.device_to_cpu:
            raise self._fatal
        results: list[TransferResult] = []
        while self._transfers:
            transfer = self._transfers[0]
            if self._fatal is None:
                try:
                    if not transfer.stream.done():
                        break
                except RuntimeError:
                    logger.exception(
                        "KV offload %s poll failed for jobs %s",
                        self._direction_name,
                        list(transfer.job_bytes),
                    )
                    transfer.failed = True
                except Exception as e:
                    logger.exception(
                        "KV offload %s poll failed for jobs %s; disabling it",
                        self._direction_name,
                        list(transfer.job_bytes),
                    )
                    self._mark_fatal(e)

            if self._fatal is not None:
                # A fatal load may still overwrite device blocks.
                if not self.device_to_cpu:
                    raise self._fatal
                self._quarantined.append(transfer)
                transfer.failed = True

            self._transfers.popleft()
            unreported_time = None
            if not transfer.failed:
                try:
                    unreported_time = transfer.stream.elapsed_seconds()
                except RuntimeError:
                    logger.debug(
                        "KV offload transfer timing unavailable", exc_info=True
                    )
                self._stream_pool.append(transfer.stream)
                self._buffer_pool.append(transfer.batch)

            for job_id, size in transfer.job_bytes.items():
                del self._job_transfers[job_id]
                results.append(
                    TransferResult(
                        job_id=job_id,
                        success=not transfer.failed,
                        fatal=self._fatal is not None,
                        transfer_size=None if transfer.failed else size,
                        transfer_time=unreported_time,
                    )
                )
                if unreported_time is not None:
                    unreported_time = 0.0
        return results

    def wait(self, job_ids: set[int]) -> None:
        seen: set[Transfer] = set()
        for job_id in job_ids:
            transfer = self._job_transfers.get(job_id)
            if transfer is None or transfer in seen:
                continue
            seen.add(transfer)
            if self._fatal is not None:
                transfer.failed = True
                continue
            try:
                transfer.stream.synchronize()
            except RuntimeError:
                logger.exception(
                    "KV offload %s wait failed for jobs %s",
                    self._direction_name,
                    list(transfer.job_bytes),
                )
                # The engine need not report the failure again from done().
                transfer.failed = True
            except Exception as e:
                logger.exception(
                    "KV offload %s wait failed for jobs %s; disabling it",
                    self._direction_name,
                    list(transfer.job_bytes),
                )
                self._mark_fatal(e)
                transfer.failed = True
        if seen and self._fatal is not None and not self.device_to_cpu:
            raise self._fatal

    def make_compute_wait(self, job_ids: set[int]) -> None:
        """Fence the newest matching transfer, which orders all earlier ones."""
        if self._fatal is not None:
            return
        for transfer in reversed(self._transfers):
            if not job_ids.isdisjoint(transfer.job_bytes):
                try:
                    transfer.stream.make_compute_wait()
                except Exception:
                    logger.exception(
                        "KV offload %s compute wait failed for jobs %s; "
                        "waiting on the host",
                        self._direction_name,
                        list(transfer.job_bytes),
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

    def submit_stores(self, jobs: Iterable[StoreJob]) -> list[int]:
        return self._store_handler.submit_stores(jobs)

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
