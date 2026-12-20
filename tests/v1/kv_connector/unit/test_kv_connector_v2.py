# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV connector API V2: transfer jobs travel on the connector channel, core
pins their blocks and orders them after the GPU steps that use those blocks,
and workers report results without any model step."""

import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Sequence
from unittest.mock import Mock

import pytest
import torch
from transformers import OPTConfig

from tests.v1.core.utils import create_scheduler
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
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
    CancelJobs,
    ConnectorEnd,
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
from vllm.distributed.kv_transfer.kv_connector.v2.worker import (
    KVConnectorWorkerRuntime,
)
from vllm.platforms import current_platform
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.engine.core import EngineCore

_TIMEOUT_S = 10


def _wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


class _Scheduler(KVConnectorScheduler):
    """Records each batch of finished jobs and each message, in order."""

    def __init__(self) -> None:
        self.specs: list[JobSpec] = []
        self.events: list[object] = []

    def take_jobs(self, scheduler_output) -> list[JobSpec]:
        specs, self.specs = self.specs, []
        return specs

    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        self.events.append([(done.job.job_id, done.ok) for done in finished])

    def on_message(self, rank: int, payload: bytes) -> None:
        self.events.append(payload)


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
        assert block.ref_cnt == 2 and not connector.events

        workers[1].send(JobResults([JobResult(job.job_id, False)]))
        output = jobs.apply(_take(channel, 1))
        assert output is not None
        assert output.finished_recving == {"req"}
        assert output.failed_recving == {"req"}
        assert connector.events == [[(job.job_id, False)]]
        assert block.ref_cnt == 1 and not jobs.has_jobs()
    finally:
        for worker in workers:
            worker.close()
        channel.close()


def test_cancelled_load_keeps_its_blocks_until_reported():
    """An aborted request's loads are cancelled on the workers. The request's
    own blocks can be freed at once: the pins keep them from reuse until every
    worker reported the load, and the request gets no load outcome."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    connector = _Scheduler()
    jobs = KVTransferJobs(connector, "test", [pool])
    jobs.bind(channel)
    try:
        [block] = pool.get_new_blocks(1)
        jobs.dispatch([_load([block.block_id])], step=1)
        [job] = _recv(worker).jobs

        jobs.cancel_loads("req")
        assert _recv(worker) == CancelJobs([job.job_id])
        pool.free_blocks([block])
        assert block.ref_cnt == 1

        worker.send(JobResults([JobResult(job.job_id, False)]))
        assert jobs.apply(_take(channel, 1)) is None
        assert connector.events == [[(job.job_id, False)]]
        assert block.ref_cnt == 0 and not jobs.has_jobs()
    finally:
        worker.close()
        channel.close()


def test_sending_to_a_stopped_worker_fails_at_once(monkeypatch):
    """Once a worker's end of the channel has closed, a command to it fails at
    once with the failure the worker reported, instead of waiting for the
    worker to connect until the execute-model timeout."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "60")
    channel, (worker,) = _open_channel(1)
    try:
        channel.send(ConnectorMessage("test", b"first"))
        _recv(worker)
        reported = threading.Event()
        channel.wake_on_report(reported.set)
        worker.send(WorkerFailed("boom"))
        assert reported.wait(_TIMEOUT_S)
        worker.close()

        errors: list[RuntimeError] = []

        def send_fails() -> bool:
            try:
                channel.send(ConnectorMessage("test", b"again"))
            except RuntimeError as e:
                errors.append(e)
            return bool(errors)

        # The engine core learns that the worker's end closed asynchronously.
        _wait_for(send_fails)
        assert "worker 0: boom" in str(errors[0])
    finally:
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
    # The test connector ignores the KV cache.
    runtime = KVConnectorWorkerRuntime(
        "V2TestConnector",
        _Worker,
        VllmConfig(),
        None,
        None,  # type: ignore[arg-type]
    )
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


def test_results_that_arrive_together_reach_the_connector_together():
    """Jobs finished by consecutive results are handed over in one batch; a
    connector message between them keeps its place."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    connector = _Scheduler()
    jobs = KVTransferJobs(connector, "test", [pool])
    jobs.bind(channel)
    try:
        blocks = pool.get_new_blocks(3)
        jobs.dispatch([_load([b.block_id]) for b in blocks], step=1)
        j1, j2, j3 = (job.job_id for job in _recv(worker).jobs)
        worker.send(JobResults([JobResult(j1, True)]))
        worker.send(ConnectorMessage("test", b"between"))
        worker.send(JobResults([JobResult(j2, True), JobResult(j3, False)]))
        output = jobs.apply(_take(channel, 3))
        assert connector.events == [[(j1, True)], b"between", [(j2, True), (j3, False)]]
        assert output is not None and output.finished_recving == {"req"}
    finally:
        worker.close()
        channel.close()


def _runtime(connector_cls: type[KVConnectorWorker]):
    # The test connectors ignore the KV cache.
    runtime = KVConnectorWorkerRuntime(
        "V2TestConnector",
        connector_cls,
        VllmConfig(),
        None,
        None,  # type: ignore[arg-type]
    )
    return runtime, EngineChannel.open(
        True, lambda *args: [runtime.init_channel(*args)]
    )


def _job(job_id: int, after_step: int) -> TransferJob:
    return TransferJob(
        job_id, "V2TestConnector", None, ConnectorEnd(b""), GPUBlocks([]), after_step
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_job_starts_whether_its_step_completed_before_or_after_it_arrived():
    """A job whose step already completed starts at once; a job waiting for a
    step starts when that step completes, with no message after it."""
    _Worker.submitted, _Worker.messages = [], []
    runtime, channel = _runtime(_Worker)
    try:
        runtime.record_step(1)
        torch.accelerator.synchronize()
        channel.send(SubmitJobs([_job(1, 1)]))
        assert [r for _, r in _take(channel, 1)] == [JobResults([JobResult(1, True)])]

        channel.send(SubmitJobs([_job(2, 2)]))
        channel.send(ConnectorMessage("V2TestConnector", b"after"))
        _wait_for(lambda: _Worker.messages == [b"after"])
        assert [j.job_id for j in _Worker.submitted] == [1]
        runtime.record_step(2)
        assert [r for _, r in _take(channel, 1)] == [JobResults([JobResult(2, True)])]
    finally:
        torch.accelerator.synchronize()
        runtime.shutdown()
        channel.close()


class _ThreadedWorker(KVConnectorWorker):
    """Finishes jobs on its own thread once released, then asks for a poll."""

    release = threading.Event()

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        self._jobs = list(jobs)
        threading.Thread(target=self._finish, daemon=True).start()

    def _finish(self) -> None:
        type(self).release.wait()
        # Polls after the first find nothing and report nothing.
        for _ in range(3):
            self.request_poll()

    def poll(self) -> None:
        jobs, self._jobs = self._jobs, []
        self.complete([JobResult(job.job_id, True) for job in jobs])


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_completion_from_another_thread_reaches_the_engine():
    """A connector that finishes work on its own thread while the connector
    thread sleeps gets its poll, and every result arrives exactly once."""
    _ThreadedWorker.release.clear()
    runtime, channel = _runtime(_ThreadedWorker)
    try:
        channel.send(SubmitJobs([_job(1, 0), _job(2, 0)]))
        _ThreadedWorker.release.set()
        reports = [r for _, r in _take(channel, 1)]
        assert reports == [JobResults([JobResult(1, True), JobResult(2, True)])]
        assert channel.take() == []
    finally:
        runtime.shutdown()
        channel.close()


def test_in_flight_store_keeps_engine_active_without_empty_steps(tmp_path):
    """After every request finished and was freed, an in-flight V2 store still
    keeps `has_requests()` True so EngineCore drains its completion and frees
    its pinned blocks instead of going idle. While waiting only for the store,
    `should_schedule()` is False and stepping does not run an empty forward."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        async_scheduling=True,
    )
    pool = scheduler.kv_cache_manager.coordinator.single_type_managers[0].block_pool
    channel, (worker,) = _open_channel(1)
    connector = _Scheduler()
    jobs = KVTransferJobs(connector, "test", [pool])
    jobs.bind(channel)
    scheduler.kv_transfer = jobs

    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.model_executor = Mock()
    core.batch_queue = deque()
    core.batch_queue_size = 2
    core.deferred_step = None
    core.is_mm_encoder_only = False
    core.is_pooling_model = False

    try:
        [block] = pool.get_new_blocks(1)
        jobs.dispatch([_save([block.block_id])], step=1)
        # The request that produced the block finished and released its ref.
        pool.free_blocks([block])
        assert block.ref_cnt == 1
        [job] = _recv(worker).jobs

        assert scheduler.has_requests()
        assert scheduler.waits_only_for_kv_transfers()
        assert not scheduler.should_schedule()
        assert not scheduler.reset_prefix_cache()

        _, executed = core.step()
        assert not executed
        _, executed = core.step_with_batch_queue()
        assert not executed
        core.model_executor.execute_model.assert_not_called()

        worker.send(JobResults([JobResult(job.job_id, True)]))
        _wait_for(lambda: not channel._incoming.empty())
        _, executed = core.step_with_batch_queue()
        assert not executed
        core.model_executor.execute_model.assert_not_called()

        assert connector.events == [[(job.job_id, True)]]
        assert block.ref_cnt == 0
        assert not jobs.has_jobs()
        assert not scheduler.has_requests()
        assert scheduler.reset_prefix_cache()
    finally:
        worker.close()
        channel.close()
