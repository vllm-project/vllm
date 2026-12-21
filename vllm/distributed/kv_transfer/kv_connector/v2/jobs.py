# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core's bookkeeping of V2 transfer jobs, on the engine thread.

Core gives each transfer a job id, pins its GPU blocks until every worker rank
has reported it, and orders it after the GPU steps that use those blocks:

- a save reads KV that the step being scheduled (or an explicit prior step)
  computes, so it waits for that step;
- a load writes blocks whose previous owner may still be accessed by a step
  already dispatched, so it waits for the last step dispatched when any of
  its destination blocks was freed (`KVCacheBlock.freed_step`).

Each request's load attempt tracks its own job set and sticky failure bit, so
multi-job loads emit exactly one terminal outcome (`finished_loads` or
`failed_loads`, never both) and cancelled attempts cannot interfere with a
later reuse of the same request id.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
    JobSpec,
)
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    CancelJobs,
    GPUBlocks,
    JobResult,
    JobResults,
    Report,
    SubmitJobs,
    TransferJob,
    WorkerFailed,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v2.channel import EngineChannel
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass(slots=True)
class _LoadAttempt:
    request_id: str
    job_ids: set[int] = field(default_factory=set)
    failed: bool = False
    cancelled: bool = False


@dataclass(slots=True)
class _Job:
    job: TransferJob
    pins: list[tuple["BlockPool", list["KVCacheBlock"]]]
    pending_ranks: set[int]
    attempt: _LoadAttempt | None = None
    ok: bool = True


class KVTransferJobs:
    def __init__(
        self,
        connector_names: Collection[str],
        block_pools: Sequence["BlockPool"],
        device_pool: "BlockPool | None" = None,
    ):
        self._connector_names = frozenset(connector_names)
        # By KV cache group id.
        self._block_pools = block_pools
        self._distinct_pools = list({id(p): p for p in block_pools}.values())
        self._device_pool = (
            device_pool
            if device_pool is not None
            else (block_pools[0] if block_pools else None)
        )
        # The number of the last step dispatched to the workers.
        self._step = 0
        self._channel: EngineChannel | None = None
        self._last_job_id = 0
        self._jobs: dict[int, _Job] = {}
        # Active load attempt per request id (at most one active per request).
        self._active_loads: dict[str, _LoadAttempt] = {}
        # Cancelled load attempts that still have jobs in flight on workers.
        self._cancelled_loads: set[int] = set()
        # Terminal request-level load outcomes not yet consumed.
        self._finished_loads: set[str] = set()
        self._failed_loads: set[str] = set()

    @property
    def last_step(self) -> int:
        return self._step

    def bind(self, channel: "EngineChannel") -> None:
        self._channel = channel

    def begin_step(self) -> int:
        """Advance to the next step number and stamp pools for step-owned
        block releases (such as CoW and Mamba checkpoint retained blocks)."""
        self._step += 1
        for pool in self._distinct_pools:
            pool.kv_step = self._step
        return self._step

    def mark_blocks_used_in_step(
        self, block_ids: Sequence[int], step: int | None = None
    ) -> None:
        """Stamp device blocks touched by `step` (such as blocks queued for KV
        zeroing before a same-pass priority preemption rolled back their
        allocation), so any later load waits for that step to finish."""
        if not block_ids or self._device_pool is None:
            return
        target_step = self._step if step is None else step
        blocks = self._device_pool.blocks
        for block_id in block_ids:
            block = blocks[block_id]
            if not block.is_null and block.freed_step < target_step:
                block.freed_step = target_step

    def has_jobs(self) -> bool:
        return bool(self._jobs)

    def num_cancelled_inflight_loads(self) -> int:
        return len(self._cancelled_loads)

    def dispatch(self, specs: Sequence[JobSpec], step: int | None = None) -> None:
        """Pin blocks and dispatch `specs` to every worker.

        `step` defaults to `self._step` (the step being scheduled, or the last
        dispatched step for out-of-step saves such as request completion)."""
        if not specs:
            return
        assert self._channel is not None
        effective_step = self._step if step is None else step
        all_ranks = range(self._channel.num_workers)
        jobs: list[TransferJob] = []
        for spec in specs:
            if spec.connector not in self._connector_names:
                raise KeyError(f"Unknown V2 KV connector: {spec.connector!r}")
            is_load = isinstance(spec.dst, GPUBlocks)
            gpu = spec.dst if is_load else spec.src
            assert isinstance(gpu, GPUBlocks)
            pins: list[tuple[BlockPool, list[KVCacheBlock]]] = []
            max_freed_step = 0
            for group in gpu.groups:
                pool = self._block_pools[group.group_id]
                pool_blocks = pool.blocks
                # Skip null blocks: they are never pooled or freed, and SWA
                # chunks can retain them to preserve page offsets.
                blocks: list[KVCacheBlock] = []
                for block_id in group.block_ids:
                    b = pool_blocks[block_id]
                    if not b.is_null:
                        blocks.append(b)
                        if is_load and b.freed_step > max_freed_step:
                            max_freed_step = b.freed_step
                if blocks:
                    pool.touch(blocks)
                    pins.append((pool, blocks))
            after_step = max_freed_step if is_load else effective_step
            self._last_job_id += 1
            job = TransferJob(
                self._last_job_id,
                spec.connector,
                spec.request_id,
                spec.src,
                spec.dst,
                after_step,
            )
            attempt: _LoadAttempt | None = None
            if is_load and spec.request_id is not None:
                attempt = self._active_loads.get(spec.request_id)
                if attempt is None:
                    attempt = _LoadAttempt(spec.request_id)
                    self._active_loads[spec.request_id] = attempt
                attempt.job_ids.add(job.job_id)
            self._jobs[job.job_id] = _Job(
                job=job,
                pins=pins,
                pending_ranks=set(all_ranks),
                attempt=attempt,
            )
            jobs.append(job)
        self._channel.send(SubmitJobs(jobs))

    def cancel_loads(self, request_id: str) -> None:
        """Cancel the active load attempt of `request_id`. Its blocks stay
        pinned until every worker reports the jobs, and the cancelled attempt
        emits no scheduler outcome even if `request_id` is later reused."""
        self._finished_loads.discard(request_id)
        self._failed_loads.discard(request_id)
        attempt = self._active_loads.pop(request_id, None)
        if attempt is None:
            return
        attempt.cancelled = True
        if attempt.job_ids:
            self._cancelled_loads.add(id(attempt))
            assert self._channel is not None
            self._channel.send(CancelJobs(sorted(attempt.job_ids)))

    def take_outcomes(
        self,
        on_done: Callable[[str, Sequence[FinishedJob]], None] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Apply all reports queued on the channel and return terminal
        request-level load outcomes `(finished_loads, failed_loads)`."""
        assert self._channel is not None
        return self.apply(self._channel.take(), on_done=on_done)

    def apply(
        self,
        reports: Sequence[tuple[int, Report]],
        on_done: Callable[[str, Sequence[FinishedJob]], None] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Apply workers' reports. Delivers consecutive finished jobs per
        connector in completion order to `on_done`, then returns
        `(finished_loads, failed_loads)`."""
        # Consecutive finished jobs for the same connector are delivered in one
        # batch; a connector switch or failure flushes to preserve ordering.
        if not reports:
            if not self._finished_loads and not self._failed_loads:
                return set(), set()
            finished_loads, failed_loads = self._finished_loads, self._failed_loads
            self._finished_loads, self._failed_loads = set(), set()
            return finished_loads, failed_loads

        pending_connector: str | None = None
        finished: list[FinishedJob] = []

        def flush() -> None:
            nonlocal pending_connector, finished
            if finished and pending_connector is not None:
                if on_done is not None:
                    on_done(pending_connector, finished)
                finished = []
                pending_connector = None

        for rank, report in reports:
            if isinstance(report, JobResults):
                for result in report.results:
                    done = self._apply_result(rank, result)
                    if done is None:
                        continue
                    conn = done.job.connector
                    if pending_connector is not None and conn != pending_connector:
                        flush()
                    pending_connector = conn
                    finished.append(done)
                continue
            flush()
            assert isinstance(report, WorkerFailed)
            raise RuntimeError(f"KV connector worker {rank} failed: {report.error}")
        flush()

        finished_loads, failed_loads = self._finished_loads, self._failed_loads
        self._finished_loads, self._failed_loads = set(), set()
        return finished_loads, failed_loads

    def _apply_result(self, rank: int, result: JobResult) -> FinishedJob | None:
        """Record `rank`'s report for `result.job_id`. Once every worker rank
        has reported, release its GPU pins and update its load attempt."""
        state = self._jobs.get(result.job_id)
        if state is None:
            raise RuntimeError(
                f"Worker {rank} reported unknown KV transfer job {result.job_id}"
            )
        if rank not in state.pending_ranks:
            raise RuntimeError(
                f"Worker {rank} sent duplicate report for KV transfer job "
                f"{result.job_id}"
            )
        state.pending_ranks.remove(rank)
        if not result.ok:
            state.ok = False
        if state.pending_ranks:
            return None
        del self._jobs[result.job_id]
        for pool, blocks in state.pins:
            pool.free_blocks(blocks)
        done = FinishedJob(state.job, state.ok)
        attempt = state.attempt
        if attempt is None:
            return done
        attempt.job_ids.discard(state.job.job_id)
        if attempt.cancelled:
            if not attempt.job_ids:
                self._cancelled_loads.discard(id(attempt))
            return done
        if not state.ok:
            attempt.failed = True
        if not attempt.job_ids:
            # All jobs of this load attempt reached terminal state.
            if self._active_loads.get(attempt.request_id) is attempt:
                del self._active_loads[attempt.request_id]
            if attempt.failed:
                self._failed_loads.add(attempt.request_id)
            else:
                self._finished_loads.add(attempt.request_id)
        return done
