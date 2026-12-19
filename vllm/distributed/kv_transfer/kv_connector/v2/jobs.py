# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core's bookkeeping of V2 transfer jobs, on the engine thread.

Core gives each transfer a job id, pins its GPU blocks until every worker has
reported it, and orders it after the GPU steps that use those blocks:

- a save reads KV that the step being scheduled computes, so it waits for
  that step;
- a load writes blocks whose previous owner may still be accessed by a step
  already dispatched, so it waits for the last step dispatched when any of
  its destination blocks was freed (`KVCacheBlock.freed_step`).

Request-level outcomes (loads finished or failed, finished requests the
connector no longer reads) reach the scheduler as a `KVConnectorOutput`, so
the scheduler handles them as it handles V1 worker outputs.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
    JobSpec,
    KVConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    CancelJobs,
    ConnectorMessage,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    JobResults,
    Report,
    SubmitJobs,
    TransferJob,
    WorkerFailed,
)
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v2.channel import EngineChannel
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput


@dataclass(slots=True)
class _Job:
    job: TransferJob
    pins: list[tuple["BlockPool", list["KVCacheBlock"]]]
    pending_workers: int
    ok: bool = True
    failed_blocks: list[GroupBlocks] = field(default_factory=list)


class KVTransferJobs:
    def __init__(
        self,
        connector: KVConnectorScheduler,
        connector_name: str,
        block_pools: Sequence["BlockPool"],
    ):
        self._connector = connector
        self._connector_name = connector_name
        # By KV cache group id.
        self._block_pools = block_pools
        self._distinct_pools = list({id(p): p for p in block_pools}.values())
        # The number of the last step dispatched to the workers.
        self._step = 0
        self._channel: EngineChannel | None = None
        self._last_job_id = 0
        self._jobs: dict[int, _Job] = {}
        # Request id -> its loads not yet reported by every worker.
        self._loads: dict[str, set[int]] = {}
        # Request-level outcomes not yet given to the scheduler.
        self._finished_loads: set[str] = set()
        self._failed_loads: set[str] = set()
        self._released: set[str] = set()

    def bind(self, channel: "EngineChannel") -> None:
        self._channel = channel

    def on_schedule(self, scheduler_output: "SchedulerOutput") -> None:
        """Number a step being scheduled, start the connector's transfers for
        it, and record it as the last step dispatched to the workers."""
        self._step += 1
        scheduler_output.kv_step = self._step
        self.dispatch(self._connector.take_jobs(scheduler_output), self._step)
        for pool in self._distinct_pools:
            pool.kv_step = self._step

    def has_jobs(self) -> bool:
        return bool(self._jobs)

    def dispatch(self, specs: Sequence[JobSpec], step: int) -> None:
        """Start `specs`; `step` is the step being scheduled."""
        if not specs:
            return
        assert self._channel is not None
        jobs: list[TransferJob] = []
        for spec in specs:
            is_load = isinstance(spec.dst, GPUBlocks)
            gpu = spec.dst if is_load else spec.src
            assert isinstance(gpu, GPUBlocks)
            pins: list[tuple[BlockPool, list[KVCacheBlock]]] = []
            for group in gpu.groups:
                pool = self._block_pools[group.group_id]
                blocks = [pool.blocks[block_id] for block_id in group.block_ids]
                pool.touch(blocks)
                pins.append((pool, blocks))
            after_step = (
                max((b.freed_step for _, bs in pins for b in bs), default=0)
                if is_load
                else step
            )
            self._last_job_id += 1
            job = TransferJob(
                self._last_job_id,
                self._connector_name,
                spec.request_id,
                spec.src,
                spec.dst,
                after_step,
            )
            self._jobs[job.job_id] = _Job(job, pins, self._channel.num_workers)
            if is_load and spec.request_id is not None:
                self._loads.setdefault(spec.request_id, set()).add(job.job_id)
            jobs.append(job)
        self._channel.send(SubmitJobs(jobs))

    def cancel_loads(self, request_id: str) -> None:
        """Cancel the loads of `request_id`, which finished before they did.
        Their blocks stay pinned until every worker has reported them, so the
        request can be freed at once; it gets no load outcome."""
        self._failed_loads.discard(request_id)
        if job_ids := self._loads.pop(request_id, None):
            assert self._channel is not None
            self._channel.send(CancelJobs(sorted(job_ids)))

    def take_output(self) -> KVConnectorOutput | None:
        """Apply the reports that arrived on the channel; see `apply`."""
        assert self._channel is not None
        return self.apply(self._channel.take())

    def apply(self, reports: Sequence[tuple[int, Report]]) -> KVConnectorOutput | None:
        """Apply workers' reports. Returns the request-level outcomes for the
        scheduler, if any."""
        # Jobs finished by consecutive results go to the connector together;
        # a message or failure in between keeps its place.
        finished: list[FinishedJob] = []
        for rank, report in reports:
            if isinstance(report, JobResults):
                for result in report.results:
                    if (done := self._apply_result(result)) is not None:
                        finished.append(done)
                continue
            if finished:
                self._connector.on_transfers_done(finished)
                finished = []
            if isinstance(report, ConnectorMessage):
                self._connector.on_message(rank, report.payload)
            else:
                assert isinstance(report, WorkerFailed)
                raise RuntimeError(f"KV connector worker {rank} failed: {report.error}")
        if finished:
            self._connector.on_transfers_done(finished)
        self._released |= self._connector.take_released_requests()
        if not (self._finished_loads or self._released):
            return None
        output = KVConnectorOutput(
            finished_recving=self._finished_loads,
            finished_sending=self._released,
            failed_recving=self._failed_loads,
        )
        self._finished_loads, self._released, self._failed_loads = set(), set(), set()
        return output

    def _apply_result(self, result: JobResult) -> FinishedJob | None:
        """Count `result`; once every worker has reported its job, release
        the job's pins and update its request."""
        state = self._jobs[result.job_id]
        state.pending_workers -= 1
        if not result.ok:
            state.ok = False
            state.failed_blocks.extend(result.failed_blocks)
        if state.pending_workers:
            return None
        del self._jobs[result.job_id]
        for pool, blocks in state.pins:
            pool.free_blocks(blocks)
        job = state.job
        done = FinishedJob(job, state.ok, state.failed_blocks)
        if not job.is_load or job.request_id is None:
            return done
        loads = self._loads.get(job.request_id)
        if loads is None:
            # Cancelled: the request is gone.
            return done
        loads.discard(job.job_id)
        if not state.ok:
            self._failed_loads.add(job.request_id)
        if not loads:
            del self._loads[job.request_id]
            self._finished_loads.add(job.request_id)
        return done
