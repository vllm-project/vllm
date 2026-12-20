# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV connector API V2: independent store/worker interfaces, connector channel,
job pinning and step ordering, failure aggregation, and native OffloadingStore."""

import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Sequence
from unittest.mock import Mock

import pytest
import torch
from transformers import OPTConfig

from tests.v1.core.utils import create_scheduler
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    get_kv_connector_cache_layout,
    kv_connector_may_load_foreign_kv,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorLogging
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
    JobSpec,
    KVConnectorWorker,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
    SaveReason,
)
from vllm.distributed.kv_transfer.kv_connector.v2.channel import (
    EngineChannel,
    WorkerChannel,
)
from vllm.distributed.kv_transfer.kv_connector.v2.coordinator import KVConnectorV2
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
from vllm.distributed.kv_transfer.kv_connector.v2.offloading import (
    OffloadingConnectorWorker,
    OffloadingStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v2.worker import (
    EventWaiter,
    KVConnectorWorkerRuntime,
)
from vllm.platforms import current_platform
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.request import RequestStatus

_TIMEOUT_S = 10


def _wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


class _Store(KVStoreConnector):
    """Records each batch of finished jobs and each message, in order."""

    def __init__(self, name: str = "test") -> None:
        self.name = name
        self.supported_group_ids = (0,)
        self.events: list[object] = []

    def lookup(
        self, request, block_hashes, local_hit_tokens, max_hit_tokens
    ) -> LookupOutcome | None:
        return None

    def prepare_load(
        self, request_id, gpu_blocks, num_local_tokens, num_external_tokens
    ) -> list[JobSpec]:
        return []

    def prepare_save(
        self,
        request,
        block_hashes,
        gpu_blocks,
        num_computed_tokens,
        boundary_states,
        reason,
    ) -> list[JobSpec]:
        return []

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


def _save(
    block_ids: list[int],
    request_id: str | None = "req",
    connector: str = "test",
) -> JobSpec:
    return JobSpec(
        connector,
        request_id,
        GPUBlocks([GroupBlocks(0, 0, block_ids)]),
        ConnectorEnd(b""),
    )


def _load(
    block_ids: list[int],
    request_id: str | None = "req",
    connector: str = "test",
) -> JobSpec:
    return JobSpec(
        connector,
        request_id,
        ConnectorEnd(b""),
        GPUBlocks([GroupBlocks(0, 0, block_ids)]),
    )


def test_jobs_wait_for_the_steps_that_use_their_blocks():
    """A save waits for the step being scheduled; a load waits for the last
    step dispatched when any of its destination blocks was freed."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    jobs = KVTransferJobs({"test": _Store()}, [pool])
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
    """Pins hold a job's blocks until every worker rank reported it; a failed
    load appears only in `failed_loads` (never `finished_loads`), and duplicate
    rank acknowledgements are rejected."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, workers = _open_channel(2)
    connector = _Store()
    jobs = KVTransferJobs({"test": connector}, [pool])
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

        # Duplicate report from rank 0 must fail fast instead of releasing pins.
        with pytest.raises(RuntimeError, match="duplicate report"):
            jobs.apply([(0, JobResults([JobResult(job.job_id, True)]))])

        workers[1].send(JobResults([JobResult(job.job_id, False)]))
        outcomes = jobs.apply(_take(channel, 1))
        assert outcomes is not None
        assert outcomes.finished_loads == set()
        assert outcomes.failed_loads == {"req"}
        assert connector.events == [[(job.job_id, False)]]
        assert block.ref_cnt == 1 and not jobs.has_jobs()
    finally:
        for worker in workers:
            worker.close()
        channel.close()


def test_multi_job_load_failure_is_sticky_and_cancel_isolates_reused_req_id():
    """A failed subjob stays sticky even if another request completes in
    between; cancelling a load detaches its attempt so reusing the same
    request_id is never affected by stale completions."""
    pool = BlockPool(num_gpu_blocks=16, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    connector = _Store()
    jobs = KVTransferJobs({"test": connector}, [pool])
    jobs.bind(channel)
    try:
        b1, b2, b3, b4, b5 = pool.get_new_blocks(5)
        jobs.dispatch(
            [
                _load([b1.block_id], request_id="reqA"),
                _load([b2.block_id], request_id="reqA"),
                _load([b3.block_id], request_id="reqB"),
            ],
            step=1,
        )
        a1, a2, b_job = _recv(worker).jobs

        # reqA's first subjob fails while reqA's second subjob is still pending,
        # and reqB succeeds in the same pass.
        worker.send(
            JobResults([JobResult(a1.job_id, False), JobResult(b_job.job_id, True)])
        )
        out1 = jobs.apply(_take(channel, 1))
        assert out1 is not None
        assert out1.finished_loads == {"reqB"}
        assert out1.failed_loads == set()

        # When reqA's second subjob succeeds, reqA must still report failed.
        worker.send(JobResults([JobResult(a2.job_id, True)]))
        out2 = jobs.apply(_take(channel, 1))
        assert out2 is not None
        assert out2.finished_loads == set()
        assert out2.failed_loads == {"reqA"}

        # Cancel an in-flight load for reqC, then reuse request_id "reqC".
        jobs.dispatch([_load([b4.block_id], request_id="reqC")], step=2)
        [old_c] = _recv(worker).jobs
        jobs.cancel_loads("reqC")
        assert _recv(worker) == CancelJobs([old_c.job_id])

        jobs.dispatch([_load([b5.block_id], request_id="reqC")], step=3)
        [new_c] = _recv(worker).jobs

        # Old cancelled failure must not poison the new attempt for reqC.
        worker.send(JobResults([JobResult(old_c.job_id, False)]))
        assert jobs.apply(_take(channel, 1)) is None

        worker.send(JobResults([JobResult(new_c.job_id, True)]))
        out3 = jobs.apply(_take(channel, 1))
        assert out3 is not None
        assert out3.finished_loads == {"reqC"}
        assert out3.failed_loads == set()
    finally:
        worker.close()
        channel.close()


def test_cancelled_load_keeps_its_blocks_until_reported():
    """An aborted request's loads are cancelled on the workers. The request's
    own blocks can be freed at once: the pins keep them from reuse until every
    worker reported the load, and the request gets no load outcome."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    connector = _Store()
    jobs = KVTransferJobs({"test": connector}, [pool])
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


def _runtime(connector_cls: type[KVConnectorWorker]):
    # The test connectors ignore the KV cache.
    runtime = KVConnectorWorkerRuntime(
        {"V2TestConnector": connector_cls},
        VllmConfig(),
        None,  # type: ignore[arg-type]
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
def test_worker_starts_a_job_only_after_its_step_completed_on_device():
    """The connector thread holds a job until the model thread's step it
    depends on has completed on the GPU, without the model thread's help."""
    _Worker.submitted, _Worker.messages = [], []
    runtime, channel = _runtime(_Worker)
    try:
        # Step 1 is a long GPU kernel; the model thread records it at once.
        torch.cuda._sleep(int(2e9))
        runtime.record_step(1)
        step_done = torch.cuda.Event()
        step_done.record()

        job = _job(1, 1)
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
    """Jobs finished by consecutive results are handed over in one batch per
    connector; a connector message or connector switch keeps ordering."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    store_a = _Store("a")
    store_b = _Store("b")
    jobs = KVTransferJobs({"a": store_a, "b": store_b}, [pool])
    jobs.bind(channel)
    try:
        blocks = pool.get_new_blocks(4)
        jobs.dispatch(
            [
                _load([blocks[0].block_id], request_id="r1", connector="a"),
                _load([blocks[1].block_id], request_id="r2", connector="b"),
                _load([blocks[2].block_id], request_id="r1", connector="a"),
                _load([blocks[3].block_id], request_id="r1", connector="a"),
            ],
            step=1,
        )
        j1, j2, j3, j4 = (job.job_id for job in _recv(worker).jobs)
        worker.send(JobResults([JobResult(j1, True), JobResult(j2, True)]))
        worker.send(ConnectorMessage("a", b"between"))
        worker.send(JobResults([JobResult(j3, True), JobResult(j4, False)]))
        outcomes = jobs.apply(_take(channel, 3))
        assert store_a.events == [[(j1, True)], b"between", [(j3, True), (j4, False)]]
        assert store_b.events == [[(j2, True)]]
        assert outcomes is not None
        assert outcomes.finished_loads == {"r2"}
        assert outcomes.failed_loads == {"r1"}
    finally:
        worker.close()
        channel.close()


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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_event_waiter_error_reports_worker_failed():
    """An exception inside a helper EventWaiter forwards WorkerFailed to the
    engine channel instead of silently killing the daemon thread."""

    class _BoomWorker(KVConnectorWorker):
        def submit(self, jobs: Sequence[TransferJob]) -> None:
            waiter = EventWaiter(
                "BoomWaiter",
                done=lambda _e, _v: (_ for _ in ()).throw(RuntimeError("waiter boom")),
                on_error=self.on_error,
            )
            ev = torch.Event(blocking=True)
            ev.record()
            waiter.put(ev, None)

    runtime, channel = _runtime(_BoomWorker)
    try:
        channel.send(SubmitJobs([_job(1, 0)]))
        [(_, report)] = _take(channel, 1)
        assert isinstance(report, WorkerFailed)
        assert "waiter boom" in report.error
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
    assert scheduler.connector is None
    channel, (worker,) = _open_channel(1)
    store = _Store()
    kv_v2 = KVConnectorV2(
        scheduler.vllm_config,
        scheduler.kv_cache_config,
        scheduler.kv_cache_manager,
        {"test": store},
    )
    kv_v2.jobs.bind(channel)
    scheduler.kv_v2 = kv_v2
    pool = scheduler.kv_cache_manager.coordinator.single_type_managers[0].block_pool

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
        kv_v2.jobs.dispatch([_save([block.block_id])], step=1)
        # The request that produced the block finished and released its ref.
        pool.free_blocks([block])
        assert block.ref_cnt == 1
        [job] = _recv(worker).jobs

        assert scheduler.has_requests()
        assert scheduler.waits_only_for_kv_transfers()
        assert not scheduler.should_schedule()
        assert not scheduler.reset_prefix_cache()
        assert not scheduler.reset_prefix_cache(reset_connector=True)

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

        assert store.events == [[(job.job_id, True)]]
        assert block.ref_cnt == 0
        assert not kv_v2.jobs.has_jobs()
        assert not scheduler.has_requests()
        assert scheduler.reset_prefix_cache()
    finally:
        worker.close()
        channel.close()


def test_default_fail_policy_and_cow_freed_step(tmp_path):
    """Under default `fail` policy, a failed V2 load emits an error output and
    frees the request cleanly without asserting in finished_loads processing.
    Step-retained CoW blocks freed via `on_step_retained_blocks_begin()` are
    stamped with the consuming step N rather than N-1."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        async_scheduling=False,
    )
    scheduler.recompute_kv_load_failures = False
    channel, (worker,) = _open_channel(1)
    store = _Store()
    kv_v2 = KVConnectorV2(
        scheduler.vllm_config,
        scheduler.kv_cache_config,
        scheduler.kv_cache_manager,
        {"test": store},
    )
    kv_v2.jobs.bind(channel)
    scheduler.kv_v2 = kv_v2
    pool = scheduler.kv_cache_manager.coordinator.single_type_managers[0].block_pool

    try:
        # Step 1 frees a step-retained block: it must receive freed_step == 1.
        [cow_block] = pool.get_new_blocks(1)
        kv_v2.on_step_retained_blocks_begin()
        pool.free_blocks([cow_block])
        assert cow_block.freed_step == 1

        # Simulate a WAITING_FOR_REMOTE_KVS request whose V2 load fails.
        from tests.v1.core.utils import create_requests

        [req] = create_requests(num_requests=1, num_tokens=32, block_size=16)
        scheduler.add_request(req)
        req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler._kv_transfer_req_ids.add(req.request_id)

        [load_block] = pool.get_new_blocks(1)
        kv_v2.jobs.dispatch([_load([load_block.block_id], request_id=req.request_id)])
        [job] = _recv(worker).jobs

        worker.send(JobResults([JobResult(job.job_id, False)]))
        _wait_for(lambda: not channel._incoming.empty())
        outputs = scheduler.update_from_output(
            SchedulerOutput.make_empty(), EMPTY_MODEL_RUNNER_OUTPUT
        )
        assert req.request_id not in scheduler.requests
        assert any(
            o.request_id == req.request_id
            for client_out in outputs.values()
            for o in client_out.outputs
        )
    finally:
        worker.close()
        channel.close()


def test_v2_offloading_store_chunked_load_and_group_normalization(tmp_path):
    """Native V2 OffloadingStoreConnector handles blocks_per_chunk > 1,
    mid-chunk local hits, synchronous idle reset, and worker group_id
    normalization without any V1 OffloadingConnector facade."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        block_size=16,
    )
    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_api_version=2,
        kv_connector_extra_config={
            "cpu_bytes_to_use": 1 << 24,
            "blocks_per_chunk": 2,
        },
    )
    from vllm.v1.kv_cache_interface import KVCacheStage

    group = scheduler.kv_cache_config.kv_cache_groups[0]
    scheduler.kv_cache_config.pipeline_stages = (
        KVCacheStage(
            bytes_per_block=group.page_size_bytes,
            layers=frozenset(group.layer_names),
        ),
    )
    scheduler.vllm_config.kv_transfer_config = kv_transfer_config

    store = OffloadingStoreConnector(
        "OffloadingConnector", scheduler.vllm_config, scheduler.kv_cache_config
    )
    try:
        hashes = [BlockHash(f"h{i}".encode()) for i in range(4)]
        info = RequestInfo(
            request_id="r1", num_prompt_tokens=64, num_tokens=64, num_computed_tokens=64
        )
        store.on_new_request(info)

        # Save 2 chunks (4 GPU blocks = 64 tokens).
        save_specs = store.prepare_save(
            info,
            hashes,
            GPUBlocks([GroupBlocks(0, 0, [1, 2, 3, 4])]),
            num_computed_tokens=64,
            boundary_states=(),
            reason=SaveReason.COMPUTED,
        )
        assert len(save_specs) == 1
        # Busy reset must be refused while save is in flight.
        assert not store.reset_cache()

        save_job = TransferJob(
            1,
            save_specs[0].connector,
            save_specs[0].request_id,
            save_specs[0].src,
            save_specs[0].dst,
            1,
        )
        store.on_transfers_done([FinishedJob(save_job, True, [])])

        # Full-prompt external lookup hits all 64 tokens (scheduler backs off 1
        # token after caching all full blocks in _update_waiting_for_remote_kv).
        info2 = RequestInfo(request_id="r2", num_prompt_tokens=64, num_tokens=64)
        store.on_new_request(info2)
        full_outcome = store.lookup(
            info2, hashes, local_hit_tokens=0, max_hit_tokens=64
        )
        assert full_outcome is not None
        assert full_outcome.num_matched_tokens == 64
        store.cancel_load_plan("r2")

        # Lookup with mid-chunk local hit (16 tokens = 1 GPU block of 2-block chunk).
        outcome = store.lookup(info2, hashes, local_hit_tokens=16, max_hit_tokens=64)
        assert outcome is not None
        assert outcome.num_matched_tokens == 48
        assert outcome.loaded_group_ids == (0,)

        load_specs = store.prepare_load(
            "r2",
            GPUBlocks([GroupBlocks(0, 0, [10, 11, 12, 13])]),
            num_local_tokens=16,
            num_external_tokens=48,
        )
        assert len(load_specs) == 1
        dst = load_specs[0].dst
        assert isinstance(dst, GPUBlocks)
        # First block index is 1 (skips block 0), 3 GPU blocks for 2 CPU chunks.
        assert dst.groups == [GroupBlocks(0, 1, [11, 12, 13])]

        load_job = TransferJob(
            2,
            load_specs[0].connector,
            load_specs[0].request_id,
            load_specs[0].src,
            load_specs[0].dst,
            0,
        )
        store.on_transfers_done([FinishedJob(load_job, True, [])])

        # Idle reset succeeds and clears the CPU store.
        assert store.reset_cache()
        assert (
            store.lookup(info2, hashes, local_hit_tokens=0, max_hit_tokens=64) is None
        )
    finally:
        store.shutdown()

    # Worker group_id normalization: reordered & omitted groups normalize cleanly;
    # unknown and duplicate group IDs raise ValueError.
    dummy_worker = OffloadingConnectorWorker.__new__(OffloadingConnectorWorker)
    dummy_worker._group_ids = (2, 5, 7)
    dummy_worker._group_index = {2: 0, 5: 1, 7: 2}
    spec = dummy_worker._to_gpu_spec(
        GPUBlocks([GroupBlocks(7, 3, [30, 31]), GroupBlocks(2, 1, [10])])
    )
    assert spec.block_ids.tolist() == [10, 30, 31]
    assert spec.group_sizes == [1, 0, 2]
    assert spec.block_indices == [1, 0, 3]

    with pytest.raises(ValueError, match="Unknown KV cache group_id"):
        dummy_worker._to_gpu_spec(GPUBlocks([GroupBlocks(99, 0, [1])]))
    with pytest.raises(ValueError, match="Duplicate KV cache group_id"):
        dummy_worker._to_gpu_spec(
            GPUBlocks([GroupBlocks(2, 0, [1]), GroupBlocks(2, 1, [2])])
        )


def test_v2_config_and_metrics_bypass_v1_factory(monkeypatch):
    """V2 capability and metrics resolution never falls back to V1
    KVConnectorFactory."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    def fail(*args, **kwargs):
        raise AssertionError("V1 KVConnectorFactory must not be called in V2 mode")

    monkeypatch.setattr(KVConnectorFactory, "get_connector_class", fail)
    monkeypatch.setattr(KVConnectorFactory, "kv_cache_access", fail)
    monkeypatch.setattr(KVConnectorFactory, "supports_hma_config", fail)

    kv_cfg = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_api_version=2,
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24},
    )
    vllm_cfg = VllmConfig(kv_transfer_config=kv_cfg)

    assert kv_cfg.kv_cache_access() is not None
    assert get_kv_connector_cache_layout(vllm_cfg) == "LBHNC"
    assert not kv_connector_may_load_foreign_kv(vllm_cfg)
    logging_helper = KVConnectorLogging(kv_cfg)
    assert logging_helper.connector_cls is None
