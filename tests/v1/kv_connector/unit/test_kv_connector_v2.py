# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV connector API V2: transfer jobs travel on the connector channel, core
pins their blocks and orders them after the GPU steps that use those blocks,
and workers report results without any model step."""

import time
from collections.abc import Callable, Collection, Sequence

import pytest
import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v2 import factory
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    JobSpec,
    KVConnectorScheduler,
    KVConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v2.channel import (
    EngineChannel,
    WorkerChannel,
)
from vllm.distributed.kv_transfer.kv_connector.v2.jobs import KVTransferJobs
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    ConnectorMessage,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    JobResults,
    Report,
    SubmitJobs,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v2.worker import (
    KVConnectorWorkerRuntime,
)
from vllm.platforms import current_platform
from vllm.v1.core.block_pool import BlockPool

_TIMEOUT_S = 10


def _wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


class _Scheduler(KVConnectorScheduler):
    def __init__(self) -> None:
        self.specs: list[JobSpec] = []
        self.done: list[tuple[int, bool]] = []

    def take_jobs(self, scheduler_output) -> list[JobSpec]:
        specs, self.specs = self.specs, []
        return specs

    def on_transfer_done(
        self, job: TransferJob, ok: bool, failed_blocks: Sequence[GroupBlocks]
    ) -> None:
        self.done.append((job.job_id, ok))


def _open_channel(
    num_workers: int,
) -> tuple[EngineChannel, list[WorkerChannel]]:
    workers: list[WorkerChannel] = []

    def init_workers(engine_id: bytes, local_only: bool, address: str):
        workers.extend(
            WorkerChannel(engine_id, local_only, address) for _ in range(num_workers)
        )
        return [(w.report_address, w.routing_id) for w in workers]

    return EngineChannel.open(True, init_workers), workers


def _recv(worker: WorkerChannel):
    deadline = time.monotonic() + _TIMEOUT_S
    while (command := worker.recv()) is None:
        assert time.monotonic() < deadline, "no command arrived"
        worker.commands.poll(10)
    return command


def _take(channel: EngineChannel, num_reports: int) -> list[tuple[int, Report]]:
    reports: list[tuple[int, Report]] = []

    def arrived() -> bool:
        reports.extend(channel.take())
        return len(reports) >= num_reports

    _wait_for(arrived)
    return reports


def _save(block_ids: list[int]) -> JobSpec:
    return JobSpec("req", GPUBlocks([GroupBlocks(0, block_ids)]), ConnectorEnd(b""))


def _load(block_ids: list[int]) -> JobSpec:
    return JobSpec("req", ConnectorEnd(b""), GPUBlocks([GroupBlocks(0, block_ids)]))


def test_jobs_wait_for_the_steps_that_use_their_blocks():
    """A save waits for the step being scheduled; a load waits for the last
    step dispatched when any of its destination blocks was freed."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    jobs = KVTransferJobs(_Scheduler(), "test", [pool])
    jobs.bind(channel)
    try:
        [b1, b2, b3] = pool.get_new_blocks(3)
        pool.kv_step = 4
        pool.free_blocks([b2])
        pool.kv_step = 6
        pool.free_blocks([b3])
        pool.touch([b2, b3])
        jobs.dispatch(
            [
                _save([b1.block_id]),
                _load([b2.block_id]),
                _load([b2.block_id, b3.block_id]),
            ],
            step=7,
        )
        command = _recv(worker)
        assert isinstance(command, SubmitJobs)
        assert [j.after_step for j in command.jobs] == [7, 4, 6]
        [b4] = pool.get_new_blocks(1)
        jobs.dispatch([_load([b4.block_id])], step=8)
        command = _recv(worker)
        assert isinstance(command, SubmitJobs)
        assert [j.after_step for j in command.jobs] == [0]
    finally:
        worker.close()
        channel.close()


def test_job_finishes_when_every_worker_reported():
    """Pins hold a job's blocks until every worker reported it; a load's
    request is finished then, and failed if any worker failed it."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, workers = _open_channel(2)
    connector = _Scheduler()
    jobs = KVTransferJobs(connector, "test", [pool])
    jobs.bind(channel)
    try:
        [block] = pool.get_new_blocks(1)
        jobs.dispatch([_load([block.block_id])], step=1)
        assert block.ref_cnt == 2
        [job] = _recv(workers[0]).jobs
        _recv(workers[1])

        workers[0].send(JobResults([JobResult(job.job_id, True)]))
        assert jobs.apply(_take(channel, 1)) is None
        assert block.ref_cnt == 2 and not connector.done

        workers[1].send(JobResults([JobResult(job.job_id, False)]))
        output = jobs.apply(_take(channel, 1))
        assert output is not None
        assert output.finished_recving == {"req"}
        assert output.failed_recving == {"req"}
        assert connector.done == [(job.job_id, False)]
        assert block.ref_cnt == 1 and not jobs.has_jobs()
    finally:
        for worker in workers:
            worker.close()
        channel.close()


class _Worker(KVConnectorWorker):
    """Records submitted jobs and completes them at once."""

    submitted: list[TransferJob] = []
    messages: list[bytes] = []

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        type(self).submitted.extend(jobs)
        self.complete([JobResult(job.job_id, True) for job in jobs])

    def cancel(self, job_ids: Collection[int]) -> None:
        pass

    def on_message(self, payload: bytes) -> None:
        type(self).messages.append(payload)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_worker_starts_a_job_only_after_its_step_completed_on_device():
    """The connector thread holds a job until the model thread's step it
    depends on has completed on the GPU, without the model thread's help."""
    factory.register_connector("V2TestConnector", __name__, "_Scheduler", "_Worker")
    vllm_config = VllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector="V2TestConnector",
            kv_role="kv_both",
            kv_connector_api_version=2,
        )
    )
    runtime = KVConnectorWorkerRuntime(vllm_config, None, None)  # type: ignore[arg-type]
    channel = EngineChannel.open(True, lambda *args: [runtime.init_channel(*args)])
    try:
        # Step 1 is a long GPU kernel; the model thread records it at once.
        torch.cuda._sleep(int(2e9))
        runtime.record_step(1)
        step_done = torch.cuda.Event()
        step_done.record()

        job = TransferJob(
            1, "V2TestConnector", None, ConnectorEnd(b""), GPUBlocks([]), 1
        )
        channel.send(SubmitJobs([job]))
        # Commands are handled in order: once the message arrived, so had the job.
        channel.send(ConnectorMessage("V2TestConnector", b"after"))
        _wait_for(lambda: _Worker.messages == [b"after"])
        assert not step_done.query() and not _Worker.submitted

        [(_, report)] = _take(channel, 1)
        assert step_done.query()
        assert report == JobResults([JobResult(1, True)])
        assert _Worker.submitted == [job]
    finally:
        torch.accelerator.synchronize()
        runtime.shutdown()
        channel.close()
