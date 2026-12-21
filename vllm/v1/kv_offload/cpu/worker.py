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
from vllm.utils.math_utils import cdiv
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


def _build_copy_plan(
    ref: CanonicalKVCacheRef,
    device_to_cpu: bool,
    runs: tuple[CopyRun, ...] | None = None,
) -> CopyPlan:
    """Unroll one data ref's mapped runs into a per-fragment CopyPlan."""
    mapping = ref.mapping
    assert mapping is not None
    local: list[int] = []
    canonical: list[int] = []
    sizes: list[int] = []
    for run in mapping.runs if runs is None else runs:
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

        """
        assert len(cpu_rows) > 0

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
        # A canonical page written by another TP needs its own slice plan on
        # load. Precompute one plan per supported source TP and ref.
        self._canonical_cross_tp_plans: list[list[dict[int, CopyPlan]]] | None = None
        if canonical_layout and not device_to_cpu:
            self._canonical_cross_tp_plans = [
                [
                    {
                        int(source_tp): _build_copy_plan(ref, device_to_cpu, runs)
                        for source_tp, runs in (
                            ref.mapping.cross_tp_runs or {}
                            if ref.mapping is not None
                            else {}
                        ).items()
                    }
                    for ref in layer_refs
                ]
                for layer_refs in layer_refs_per_group
            ]
        # Precompute the descriptor count per block for each source layout.
        self._frags_per_block: list[dict[int, int]] = []
        for g_idx, plans in enumerate(self._canonical_copy_plans or ()):
            local_count = sum(plan.num_frags for plan in plans)
            counts = {0: local_count}
            if self._canonical_cross_tp_plans is not None:
                for local, alternatives in zip(
                    plans, self._canonical_cross_tp_plans[g_idx], strict=True
                ):
                    for tp, plan in alternatives.items():
                        counts.setdefault(tp, local_count)
                        counts[tp] += plan.num_frags - local.num_frags
            self._frags_per_block.append(counts)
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
        if self._frags_per_block:
            return sum(
                size * counts[0]
                for size, counts in zip(
                    group_sizes, self._frags_per_block, strict=True
                )
            )
        return sum(
            size * len(refs)
            for size, refs in zip(
                group_sizes, self.layer_refs_per_group, strict=True
            )
        )

    def _group_source_tps(
        self,
        source_tps: np.ndarray,
        group_sizes: Sequence[int],
        block_indices: Sequence[int],
    ) -> list[np.ndarray]:
        """Expand chunk source-TP labels to one label per device block."""
        per_group: list[np.ndarray] = []
        offset = 0
        for size, index in zip(group_sizes, block_indices, strict=True):
            skip = index % self.blocks_per_chunk
            count = cdiv(skip + size, self.blocks_per_chunk) if size else 0
            tps = source_tps[offset : offset + count]
            offset += count
            if self.blocks_per_chunk > 1:
                tps = np.repeat(tps, self.blocks_per_chunk)[skip : skip + size]
            per_group.append(tps)
        assert offset == len(source_tps)
        return per_group

    def _estimate_max_copy_ops_with_sources(
        self, device_ptrs: DevicePointers, source_tps: np.ndarray
    ) -> int:
        """Descriptor upper bound for a cross-TP load, by source TP."""
        group_sources = self._group_source_tps(
            source_tps,
            device_ptrs.group_block_counts,
            device_ptrs.block_indices,
        )
        total = 0
        for g_idx, tps in enumerate(group_sources):
            counts = self._frags_per_block[g_idx]
            for tp, n in zip(*np.unique(tps, return_counts=True), strict=True):
                total += int(n) * counts.get(int(tp), counts[0])
        return total

    def _canonical_plan(self, g_idx: int, ref_idx: int, source_tp: int) -> CopyPlan:
        """Copy plan for one ref, selecting the source TP's layout on load."""
        assert self._canonical_copy_plans is not None
        static_plan = self._canonical_copy_plans[g_idx][ref_idx]
        if source_tp == 0:
            return static_plan
        cross_plans = (
            None
            if self._canonical_cross_tp_plans is None
            else self._canonical_cross_tp_plans[g_idx][ref_idx]
        )
        plan = None if cross_plans is None else cross_plans.get(source_tp)
        if plan is not None:
            return plan
        mapping = self.layer_refs_per_group[g_idx][ref_idx].mapping
        if mapping is not None and mapping.parallelism_agnostic:
            # Attention and replicated short-conv canonical pages do not
            # depend on the writer's TP; the local plan reads them directly.
            return static_plan
        raise RuntimeError(
            "Canonical load has no copy plan for source TP "
            f"{source_tp} on group {g_idx} tensor "
            f"{self.layer_refs_per_group[g_idx][ref_idx].tensor_idx}"
        )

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
        block_source_tps: np.ndarray | None = None,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the direct (worker-private)
        layout: one whole-page copy per (block, ref).

        Returns (op_idx past the filled descriptors, bytes added)."""
        assert block_source_tps is None or not block_source_tps.any(), (
            "cross-TP canonical chunks require the canonical layout"
        )
        num_bytes = 0
        for d, data_ref in enumerate(self.layer_refs_per_group[g_idx]):
            t_idx = data_ref.tensor_idx
            end_idx = op_idx + group_size

            ptr_start = dev_ptr_offset + d * group_size
            dev_ptrs = device_ptrs.ptrs[ptr_start : ptr_start + group_size]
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
        device_ptrs: DevicePointers,
        dev_ptr_offset: int,
        cpu_block_ids: np.ndarray,
        group_size: int,
        cpu_skip_count: int,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
        block_source_tps: np.ndarray | None = None,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the canonical layout:
        scatter each block through the ref's precomputed CopyPlan, keeping
        only the blocks this rank writes.

        Blocks loaded from a canonical page written by another source TP
        select that TP's slice plan; zero means the local plan.

        Returns (op_idx past the filled descriptors, bytes added)."""
        assert self._canonical_copy_plans is not None
        if group_size > len(self._scratch_bases_cpu):
            self._scratch_bases_cpu = np.empty(group_size, dtype=np.uint64)

        if block_source_tps is not None and block_source_tps.any():
            source_tp_groups: list[tuple[int, np.ndarray | None]] = [
                (int(source_tp), block_source_tps == source_tp)
                for source_tp in np.unique(block_source_tps)
            ]
        else:
            source_tp_groups = [(0, None)]

        num_bytes = 0
        for ref_idx, data_ref in enumerate(self.layer_refs_per_group[g_idx]):
            t_idx = data_ref.tensor_idx

            # 1. Base byte pointer of every block on each side
            ptr_start = dev_ptr_offset + ref_idx * group_size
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

            for source_tp, mask in source_tp_groups:
                plan = self._canonical_plan(g_idx, ref_idx, source_tp)
                if plan.num_frags == 0:
                    continue
                if mask is None:
                    src_bases = block_bases_src
                    dst_bases = block_bases_dst
                else:
                    src_bases = block_bases_src[mask]
                    dst_bases = block_bases_dst[mask]
                num_active_blocks = len(src_bases)
                if num_active_blocks == 0:
                    continue

                # 3. Expand (block base + fragment offset) into one descriptor
                #    per (block, fragment), writing straight into the descriptor
                #    buffers: reshaping a contiguous 1D slice is a view, so the
                #    broadcasts below allocate nothing
                end_idx = op_idx + num_active_blocks * plan.num_frags
                np.add(
                    src_bases[:, None],
                    plan.frag_offsets_src[None, :],
                    out=all_src[op_idx:end_idx].reshape(
                        num_active_blocks, plan.num_frags
                    ),
                )
                np.add(
                    dst_bases[:, None],
                    plan.frag_offsets_dst[None, :],
                    out=all_dst[op_idx:end_idx].reshape(
                        num_active_blocks, plan.num_frags
                    ),
                )
                all_sizes[op_idx:end_idx].reshape(
                    num_active_blocks, plan.num_frags
                )[:] = plan.frag_sizes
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

        group_sources: list[np.ndarray] | None = None
        if not self.device_to_cpu and isinstance(cpu_spec, CPULoadStoreSpec):
            if cpu_spec.source_tps is not None:
                group_sources = self._group_source_tps(
                    cpu_spec.source_tps,
                    device_ptrs.group_block_counts,
                    device_ptrs.block_indices,
                )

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
                block_source_tps=(
                    None if group_sources is None else group_sources[g.group_idx]
                ),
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

        """
        super().__init__(
            cpu_rows,
            blocks_per_chunk,
            layer_refs_per_group,
            device_to_cpu,
            canonical_layout,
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

        source_tps = (
            cpu_spec.source_tps
            if not self.device_to_cpu and isinstance(cpu_spec, CPULoadStoreSpec)
            else None
        )
        if source_tps is not None:
            if not self._frags_per_block:
                raise ValueError("Cross-TP loads require the canonical layout")
            num_copy_ops = self._estimate_max_copy_ops_with_sources(
                device_ptrs, source_tps
            )
        else:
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
        layer_refs = endpoint.layer_refs_per_group

        def make_handler(device_to_cpu: bool) -> SingleDirectionOffloadingHandler:
            return SingleDirectionOffloadingHandler(
                cpu_rows=cpu_rows,
                blocks_per_chunk=blocks_per_chunk,
                layer_refs_per_group=layer_refs,
                device_to_cpu=device_to_cpu,
                canonical_layout=canonical_layout,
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
