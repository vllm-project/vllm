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

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
    JobSpec,
    KVConnectorWorker,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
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
    GPUBlocks,
    GroupBlocks,
    JobResult,
    JobResults,
    Report,
    SubmitJobs,
    TransferJob,
    WorkerFailed,
)
from vllm.distributed.kv_transfer.kv_connector.v2.offloading.config import (
    create_validated_cpu_spec,
    validate_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v2.offloading.scheduler import (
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
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import KVCacheStage
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

_TIMEOUT_S = 10


def _wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


class _Store(KVStoreConnector):
    """Minimal test store recording finished-job batches and load-plan events."""

    def __init__(self, name: str = "test") -> None:
        self.name = name
        self.events: list[object] = []
        self.lookup_result: LookupOutcome | None = None
        self.load_specs: list[JobSpec] = []
        self.cancelled_plans: list[str] = []
        self.finish_specs: list[JobSpec] = []

    def lookup(
        self, request, block_hashes, local_hit_tokens, max_hit_tokens
    ) -> LookupOutcome | None:
        return self.lookup_result

    def prepare_load(
        self, request_id, gpu_blocks, num_local_tokens, num_external_tokens
    ) -> list[JobSpec]:
        return list(self.load_specs)

    def cancel_load_plan(self, request_id: str) -> None:
        self.cancelled_plans.append(request_id)

    def prepare_save(
        self,
        request,
        block_hashes,
        resolve_blocks,
    ) -> list[JobSpec]:
        return []

    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        self.events.append([(done.job.job_id, done.ok) for done in finished])

    def on_request_finished(
        self, request, block_hashes, resolve_blocks
    ) -> list[JobSpec]:
        specs = list(self.finish_specs)
        self.finish_specs = []
        return specs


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


def _make_offloading_scheduler(tmp_path, extra_config: dict, async_scheduling=False):
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        block_size=16,
        async_scheduling=async_scheduling,
    )
    grp = scheduler.kv_cache_config.kv_cache_groups[0]
    scheduler.kv_cache_config.pipeline_stages = (
        KVCacheStage(
            bytes_per_block=grp.page_size_bytes,
            layers=frozenset(grp.layer_names),
        ),
    )
    scheduler.vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_api_version=2,
        kv_connector_extra_config=extra_config,
    )
    return scheduler, grp.page_size_bytes


def test_jobs_wait_for_the_steps_that_use_their_blocks():
    """A save waits for the step being scheduled; a load waits for the last
    step dispatched when any of its destination blocks was freed or zeroed."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    jobs = KVTransferJobs(["test"], [pool])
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

        # A block freed before step 9 but still queued for KV zeroing in step 9
        # receives the step-9 fence so any later load waits for zeroing.
        [b5] = pool.get_new_blocks(1)
        pool.free_blocks([b5])
        jobs.mark_blocks_used_in_step([b5.block_id], step=9)
        [reallocated] = pool.get_new_blocks(1)
        assert reallocated.block_id == b5.block_id
        jobs.dispatch([_load([reallocated.block_id])], step=9)
        command = _recv(worker)
        assert isinstance(command, SubmitJobs)
        assert [j.after_step for j in command.jobs] == [9]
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
    jobs = KVTransferJobs(["test"], [pool])
    jobs.bind(channel)
    try:
        [block] = pool.get_new_blocks(1)
        jobs.dispatch([_load([block.block_id])], step=1)
        assert block.ref_cnt == 2
        [job] = _recv(workers[0]).jobs
        _recv(workers[1])

        workers[0].send(JobResults([JobResult(job.job_id, True)]))
        finished, failed = jobs.apply(
            _take(channel, 1),
            on_done=lambda _c, done: connector.on_transfers_done(done),
        )
        assert finished == set() and failed == set()
        assert block.ref_cnt == 2 and not connector.events

        # Duplicate report from rank 0 must fail fast instead of releasing pins.
        with pytest.raises(RuntimeError, match="duplicate report"):
            jobs.apply([(0, JobResults([JobResult(job.job_id, True)]))])

        workers[1].send(JobResults([JobResult(job.job_id, False)]))
        finished, failed = jobs.apply(
            _take(channel, 1),
            on_done=lambda _c, done: connector.on_transfers_done(done),
        )
        assert finished == set()
        assert failed == {"req"}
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
    jobs = KVTransferJobs(["test"], [pool])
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
        finished1, failed1 = jobs.apply(_take(channel, 1))
        assert finished1 == {"reqB"}
        assert failed1 == set()

        # When reqA's second subjob succeeds, reqA must still report failed.
        worker.send(JobResults([JobResult(a2.job_id, True)]))
        finished2, failed2 = jobs.apply(_take(channel, 1))
        assert finished2 == set()
        assert failed2 == {"reqA"}

        # Cancel an in-flight load for reqC, then reuse request_id "reqC".
        jobs.dispatch([_load([b4.block_id], request_id="reqC")], step=2)
        [old_c] = _recv(worker).jobs
        jobs.cancel_loads("reqC")
        assert _recv(worker) == CancelJobs([old_c.job_id])

        jobs.dispatch([_load([b5.block_id], request_id="reqC")], step=3)
        [new_c] = _recv(worker).jobs

        # Old cancelled failure must not poison the new attempt for reqC.
        worker.send(JobResults([JobResult(old_c.job_id, False)]))
        assert jobs.apply(_take(channel, 1)) == (set(), set())

        worker.send(JobResults([JobResult(new_c.job_id, True)]))
        finished3, failed3 = jobs.apply(_take(channel, 1))
        assert finished3 == {"reqC"}
        assert failed3 == set()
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
    jobs = KVTransferJobs(["test"], [pool])
    jobs.bind(channel)
    try:
        [block] = pool.get_new_blocks(1)
        jobs.dispatch([_load([block.block_id])], step=1)
        [job] = _recv(worker).jobs

        jobs.cancel_loads("req")
        assert jobs.num_cancelled_inflight_loads() == 1
        assert _recv(worker) == CancelJobs([job.job_id])
        pool.free_blocks([block])
        assert block.ref_cnt == 1

        worker.send(JobResults([JobResult(job.job_id, False)]))
        assert jobs.apply(
            _take(channel, 1),
            on_done=lambda _c, done: connector.on_transfers_done(done),
        ) == (set(), set())
        assert connector.events == [[(job.job_id, False)]]
        assert block.ref_cnt == 0 and not jobs.has_jobs()
        assert jobs.num_cancelled_inflight_loads() == 0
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
        channel.send(CancelJobs([]))
        _recv(worker)
        reported = threading.Event()
        channel.wake_on_report(reported.set)
        worker.send(WorkerFailed("boom"))
        assert reported.wait(_TIMEOUT_S)
        worker.close()

        errors: list[RuntimeError] = []

        def send_fails() -> bool:
            try:
                channel.send(CancelJobs([]))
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

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        type(self).submitted.extend(jobs)
        self.complete([JobResult(job.job_id, True) for job in jobs])

    def cancel(self, job_ids: Collection[int]) -> None:
        pass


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
    _Worker.submitted = []
    runtime, channel = _runtime(_Worker)
    try:
        # Step 1 is a long GPU kernel; the model thread records it at once.
        torch.cuda._sleep(int(2e9))
        runtime.record_step(1)
        step_done = torch.cuda.Event()
        step_done.record()

        job = _job(1, 1)
        probe = _job(99, 0)
        channel.send(SubmitJobs([job]))
        # Commands are handled in order: once the step-0 probe completes, job 1
        # has been received and held waiting on step 1.
        channel.send(SubmitJobs([probe]))
        [(_, probe_report)] = _take(channel, 1)
        assert probe_report == JobResults([JobResult(99, True)])
        assert not step_done.query() and _Worker.submitted == [probe]

        [(_, report)] = _take(channel, 1)
        assert step_done.query()
        assert report == JobResults([JobResult(1, True)])
        assert _Worker.submitted == [probe, job]
    finally:
        torch.accelerator.synchronize()
        runtime.shutdown()
        channel.close()


def test_results_that_arrive_together_reach_the_connector_together():
    """Jobs finished by consecutive results are handed over in one batch per
    connector; a connector switch keeps ordering."""
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=16)
    channel, (worker,) = _open_channel(1)
    stores = {"a": _Store("a"), "b": _Store("b")}
    jobs = KVTransferJobs(stores.keys(), [pool])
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
        worker.send(JobResults([JobResult(j3, True), JobResult(j4, False)]))
        finished, failed = jobs.apply(
            _take(channel, 2),
            on_done=lambda conn, done: stores[conn].on_transfers_done(done),
        )
        assert stores["a"].events == [[(j1, True)], [(j3, True), (j4, False)]]
        assert stores["b"].events == [[(j2, True)]]
        assert finished == {"r2"}
        assert failed == {"r1"}
    finally:
        worker.close()
        channel.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_job_starts_whether_its_step_completed_before_or_after_it_arrived():
    """A job whose step already completed starts at once; a job waiting for a
    step starts when that step completes, with no message after it."""
    _Worker.submitted = []
    runtime, channel = _runtime(_Worker)
    try:
        runtime.record_step(1)
        torch.accelerator.synchronize()
        channel.send(SubmitJobs([_job(1, 1)]))
        assert [r for _, r in _take(channel, 1)] == [JobResults([JobResult(1, True)])]

        channel.send(SubmitJobs([_job(2, 2)]))
        channel.send(SubmitJobs([_job(99, 0)]))
        assert [r for _, r in _take(channel, 1)] == [JobResults([JobResult(99, True)])]
        assert [j.job_id for j in _Worker.submitted] == [1, 99]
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
    kv_v2.bind(channel)
    scheduler.kv_v2 = kv_v2
    pool = scheduler.kv_cache_manager.coordinator.single_type_managers[0].block_pool

    core = EngineCore.__new__(EngineCore)
    core.kv_channel = channel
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
        assert not kv_v2.has_pending_work()
        assert not scheduler.has_requests()
        assert scheduler.reset_prefix_cache()
    finally:
        worker.close()
        channel.close()


def test_default_fail_policy_and_cow_freed_step(tmp_path):
    """Under default `fail` policy from KVTransferConfig, a failed V2 load
    emits an error output and frees the request cleanly without asserting in
    finished_loads processing. Step-retained CoW blocks freed via
    `on_step_retained_blocks_begin()` are stamped with step N rather than N-1."""
    base, _ = _make_offloading_scheduler(tmp_path, {"cpu_bytes_to_use": 1 << 20})
    scheduler = Scheduler(
        vllm_config=base.vllm_config,
        kv_cache_config=base.kv_cache_config,
        block_size=16,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(base.vllm_config),
    )
    assert scheduler.connector is None
    assert scheduler.kv_v2 is not None
    assert not scheduler.recompute_kv_load_failures
    channel, (worker,) = _open_channel(1)
    kv_v2 = scheduler.kv_v2
    kv_v2.bind(channel)
    pool = scheduler.kv_cache_manager.coordinator.single_type_managers[0].block_pool

    try:
        # Step 1 frees a step-retained block: it must receive freed_step == 1.
        [cow_block] = pool.get_new_blocks(1)
        kv_v2.on_step_retained_blocks_begin()
        pool.free_blocks([cow_block])
        assert cow_block.freed_step == 1

        # Seed CPU store, drop GPU cache, then fail a real V2 CPU load.
        [seed, req] = create_requests(
            num_requests=2,
            num_tokens=32,
            same_prompt=True,
            block_size=16,
            req_ids=["seed_fail", "req_fail"],
        )
        scheduler.add_request(seed)
        scheduler.schedule()
        [save_job] = _recv(worker).jobs
        worker.send(JobResults([JobResult(save_job.job_id, True)]))
        _wait_for(lambda: not channel._incoming.empty())
        scheduler.apply_kv_transfer_reports()
        scheduler.finish_requests([seed.request_id], RequestStatus.FINISHED_STOPPED)
        assert scheduler.reset_prefix_cache(reset_connector=False)

        scheduler.add_request(req)
        scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        [job] = _recv(worker).jobs
        assert job.is_load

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
        scheduler.shutdown()
        worker.close()
        channel.close()


def test_aborted_async_load_clears_computed_tokens(tmp_path):
    """Aborting an unfinished V2 async load resets the optimistic
    `num_computed_tokens` to 0 before freeing and cancels the worker load."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        async_scheduling=False,
    )
    channel, (worker,) = _open_channel(1)
    kv_v2 = KVConnectorV2(
        scheduler.vllm_config,
        scheduler.kv_cache_config,
        scheduler.kv_cache_manager,
        {"test": _Store()},
    )
    kv_v2.bind(channel)
    scheduler.kv_v2 = kv_v2
    pool = scheduler.kv_cache_manager.block_pool

    try:
        [req] = create_requests(num_requests=1, num_tokens=32, block_size=16)
        scheduler.add_request(req)
        req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        req.num_computed_tokens = 32
        [blk] = pool.get_new_blocks(1)
        kv_v2.jobs.dispatch([_load([blk.block_id], request_id=req.request_id)])
        [job] = _recv(worker).jobs

        scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
        assert req.num_computed_tokens == 0
        assert _recv(worker) == CancelJobs([job.job_id])
        worker.send(JobResults([JobResult(job.job_id, False)]))
        _wait_for(lambda: not channel._incoming.empty())
        assert scheduler.apply_kv_transfer_reports() == {}
        pool.free_blocks([blk])
    finally:
        worker.close()
        channel.close()


def test_coordinator_finish_pins_and_load_plan_guards(tmp_path):
    """Coordinator dispatches final save jobs on request finish whose block
    pins outlive immediate request release, cancels unconsumed load plans at
    schedule end, and rejects empty load jobs for a positive hit."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        async_scheduling=False,
    )
    channel, (worker,) = _open_channel(1)
    store_a = _Store("a")
    kv_v2 = KVConnectorV2(
        scheduler.vllm_config,
        scheduler.kv_cache_config,
        scheduler.kv_cache_manager,
        {"a": store_a},
    )
    kv_v2.bind(channel)
    scheduler.kv_v2 = kv_v2
    pool = scheduler.kv_cache_manager.block_pool

    try:
        # 1. Final save job dispatched on request finish keeps its GPU block
        #    pinned even though the request itself is freed immediately.
        [req] = create_requests(num_requests=1, num_tokens=32, block_size=16)
        scheduler.add_request(req)
        scheduler.schedule()
        req_blocks = scheduler.kv_cache_manager.get_block_ids(req.request_id)[0]
        assert len(req_blocks) == 2

        store_a.finish_specs = [
            _save([req_blocks[0]], request_id=req.request_id, connector="a")
        ]
        spy = Mock(wraps=scheduler.kv_cache_manager.get_block_ids_for_computed_tokens)
        scheduler.kv_cache_manager.get_block_ids_for_computed_tokens = spy
        scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_STOPPED)
        assert spy.call_count == 0
        [save_job] = _recv(worker).jobs
        assert req.request_id not in scheduler.requests
        assert not kv_v2.can_reset_cache()
        assert pool.blocks[req_blocks[0]].ref_cnt == 1

        # Complete the final save job: block pin drops cleanly.
        worker.send(JobResults([JobResult(save_job.job_id, True)]))
        _wait_for(lambda: not channel._incoming.empty())
        scheduler.apply_kv_transfer_reports()
        assert pool.blocks[req_blocks[0]].ref_cnt == 0
        assert not kv_v2.has_pending_work()

        # 2. Unconsumed load plan is cancelled at on_schedule() end.
        [req_skip] = create_requests(
            num_requests=1, num_tokens=32, block_size=16, req_ids=["r_skip"]
        )
        store_a.lookup_result = LookupOutcome(
            num_matched_tokens=16, loaded_group_ids=(0,)
        )
        assert kv_v2.lookup_external_hit(req_skip, 0, 32) is not None
        assert not kv_v2.can_reset_cache()
        kv_v2.on_schedule(SchedulerOutput.make_empty(), {})
        assert "r_skip" in store_a.cancelled_plans
        assert kv_v2.can_reset_cache()

        # 3. Positive hit whose store returns empty load jobs fails fast.
        [req_empty] = create_requests(
            num_requests=1, num_tokens=32, block_size=16, req_ids=["r_empty"]
        )
        assert kv_v2.lookup_external_hit(req_empty, 0, 32) is not None
        store_a.load_specs = []
        with pytest.raises(RuntimeError, match="returned no load jobs"):
            kv_v2.prepare_load(req_empty, 0, 16)
    finally:
        worker.close()
        channel.close()


def test_reset_preflight_preserves_running_and_channel_disconnect_wakes(tmp_path):
    """Busy V2 reset_prefix_cache returns False before preempting running
    requests, and EngineChannel wakes on peer disconnect even without
    WorkerFailed or a subsequent command send."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path),
        enable_prefix_caching=True,
        async_scheduling=False,
    )
    channel, (worker,) = _open_channel(1)
    kv_v2 = KVConnectorV2(
        scheduler.vllm_config,
        scheduler.kv_cache_config,
        scheduler.kv_cache_manager,
        {"test": _Store()},
    )
    kv_v2.bind(channel)
    scheduler.kv_v2 = kv_v2
    pool = scheduler.kv_cache_manager.block_pool

    try:
        [req] = create_requests(num_requests=1, num_tokens=16, block_size=16)
        scheduler.add_request(req)
        scheduler.schedule()
        assert len(scheduler.running) == 1

        [blk] = pool.get_new_blocks(1)
        kv_v2.jobs.dispatch([_save([blk.block_id])])
        [job] = _recv(worker).jobs

        # Must fail preflight without preempting the running request.
        assert not scheduler.reset_prefix_cache(
            reset_running_requests=True, reset_connector=True
        )
        assert len(scheduler.running) == 1

        worker.send(JobResults([JobResult(job.job_id, True)]))
        _wait_for(lambda: not channel._incoming.empty())
        scheduler.apply_kv_transfer_reports()
        pool.free_blocks([blk])

        # Closing worker's channel without WorkerFailed still wakes the engine
        # and raises on take() with no further command sent.
        woken = threading.Event()
        assert channel.wake_on_report(woken.set)
        worker.close()
        assert woken.wait(timeout=_TIMEOUT_S)
        with pytest.raises(RuntimeError, match="KV connector channel stopped"):
            channel.take()
    finally:
        channel.close()


def test_v2_offloading_store_chunked_load_and_max_load_tokens(tmp_path):
    """Native V2 OffloadingStoreConnector handles blocks_per_chunk > 1,
    mid-chunk local hits, request-level max_load_tokens, and idle reset."""
    scheduler, _ = _make_offloading_scheduler(
        tmp_path,
        {"cpu_bytes_to_use": 1 << 24, "blocks_per_chunk": 2},
    )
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
            lambda: GPUBlocks([GroupBlocks(0, 0, [1, 2, 3, 4])]),
        )
        assert len(save_specs) == 1
        assert not store.reset_cache()

        save_job = TransferJob(
            1,
            save_specs[0].connector,
            save_specs[0].request_id,
            save_specs[0].src,
            save_specs[0].dst,
            1,
        )
        store.on_transfers_done([FinishedJob(save_job, True)])
        stats = store.get_stats()
        assert isinstance(stats, KVConnectorStats)
        assert stats.reduce()

        # Full-prompt lookup hits all 64 tokens; a chunk-aligned trim loads only
        # the requested prefix, while an unaligned trim fails loudly instead of
        # silently under-loading GPU blocks.
        info2 = RequestInfo(request_id="r2", num_prompt_tokens=64, num_tokens=64)
        store.on_new_request(info2)
        full_outcome = store.lookup(
            info2, hashes, local_hit_tokens=0, max_hit_tokens=64
        )
        assert full_outcome is not None and full_outcome.num_matched_tokens == 64
        with pytest.raises(ValueError, match="unaligned end token"):
            store.prepare_load(
                "r2",
                GPUBlocks([GroupBlocks(0, 0, [10, 11, 12, 13])]),
                num_local_tokens=0,
                num_external_tokens=48,
            )

        assert (
            store.lookup(info2, hashes, local_hit_tokens=0, max_hit_tokens=64)
            is not None
        )
        trimmed_specs = store.prepare_load(
            "r2",
            GPUBlocks([GroupBlocks(0, 0, [10, 11, 12, 13])]),
            num_local_tokens=0,
            num_external_tokens=32,
        )
        assert len(trimmed_specs) == 1
        assert trimmed_specs[0].dst == GPUBlocks([GroupBlocks(0, 0, [10, 11])])
        store.on_transfers_done(
            [
                FinishedJob(
                    TransferJob(
                        99,
                        trimmed_specs[0].connector,
                        trimmed_specs[0].request_id,
                        trimmed_specs[0].src,
                        trimmed_specs[0].dst,
                        0,
                    ),
                    True,
                )
            ]
        )

        # max_load_tokens caps external tokens beyond local_hit_tokens.
        r0 = RequestInfo(
            request_id="r0",
            num_prompt_tokens=64,
            num_tokens=64,
            kv_transfer_params={"max_load_tokens": 0},
        )
        store.on_new_request(r0)
        assert store.lookup(r0, hashes, local_hit_tokens=0, max_hit_tokens=64) is None

        r32 = RequestInfo(
            request_id="r32",
            num_prompt_tokens=64,
            num_tokens=64,
            kv_transfer_params={"max_load_tokens": 32},
        )
        store.on_new_request(r32)
        out = store.lookup(r32, hashes, local_hit_tokens=0, max_hit_tokens=64)
        assert out is not None and out.num_matched_tokens == 32
        store.cancel_load_plan("r32")
        out_mid = store.lookup(r32, hashes, local_hit_tokens=16, max_hit_tokens=64)
        assert out_mid is not None and out_mid.num_matched_tokens == 16
        store.cancel_load_plan("r32")

        # Mid-chunk local hit (16 tokens = 1 GPU block of 2-block chunk).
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
        store.on_transfers_done([FinishedJob(load_job, True)])

        # Idle reset succeeds and clears the CPU store.
        assert store.reset_cache()
        assert (
            store.lookup(info2, hashes, local_hit_tokens=0, max_hit_tokens=64) is None
        )
    finally:
        store.shutdown()


def test_v2_offloading_prompt_only_and_failed_load_cursor_reset(tmp_path):
    """V2 OffloadingStoreConnector honors `offload_prompt_only` without
    resolving block tables on decode and resets save cursors after a failed
    CPU load."""
    sched, _ = _make_offloading_scheduler(tmp_path, {"cpu_bytes_to_use": 1 << 20})
    store = OffloadingStoreConnector(
        "OffloadingConnector", sched.vllm_config, sched.kv_cache_config
    )
    try:
        hashes = [BlockHash(f"p{i}".encode()) for i in range(4)]
        prefill_info = RequestInfo(
            request_id="r1", num_prompt_tokens=32, num_tokens=32, num_computed_tokens=32
        )
        store.on_new_request(prefill_info)
        resolved_calls = 0

        def resolve_blocks() -> GPUBlocks:
            nonlocal resolved_calls
            resolved_calls += 1
            return GPUBlocks([GroupBlocks(0, 0, [1, 2, 3, 4])])

        specs = store.prepare_save(prefill_info, hashes, resolve_blocks)
        assert len(specs) == 1
        assert resolved_calls == 1
        job = TransferJob(
            1, specs[0].connector, specs[0].request_id, specs[0].src, specs[0].dst, 1
        )
        store.on_transfers_done([FinishedJob(job, True)])

        # Decode adds tokens past num_prompt_tokens=32: skipped without
        # resolving block tables.
        decode_info = RequestInfo(
            request_id="r1", num_prompt_tokens=32, num_tokens=64, num_computed_tokens=64
        )
        assert store.prepare_save(decode_info, hashes, resolve_blocks) == []
        assert resolved_calls == 1

        # A failed CPU load resets the save cursor advanced in prepare_load()
        # so recomputed chunks offload even without another lookup().
        load_info = RequestInfo(
            request_id="r2", num_prompt_tokens=32, num_tokens=32, num_computed_tokens=0
        )
        store.on_new_request(load_info)
        hit = store.lookup(load_info, hashes, local_hit_tokens=0, max_hit_tokens=32)
        assert hit is not None and hit.num_matched_tokens == 32
        [load_spec] = store.prepare_load(
            "r2", GPUBlocks([GroupBlocks(0, 0, [5, 6])]), 0, 32
        )
        load_job = TransferJob(
            2,
            load_spec.connector,
            load_spec.request_id,
            load_spec.src,
            load_spec.dst,
            0,
        )
        store.on_transfers_done([FinishedJob(load_job, False)])
        recompute_info = RequestInfo(
            request_id="r2", num_prompt_tokens=32, num_tokens=32, num_computed_tokens=32
        )
        # Recompute with a fresh hash (no reset_cache) still offers chunk 0.
        new_hashes = [BlockHash(f"n{i}".encode()) for i in range(4)]
        assert len(store.prepare_save(recompute_info, new_hashes, resolve_blocks)) == 1

        # Preemption increments num_preemptions and resets the save cursor even
        # when lookup() is skipped (e.g. skip_reading_external_kv=True).
        preempted_hashes = [BlockHash(f"q{i}".encode()) for i in range(4)]
        preempted_info = RequestInfo(
            request_id="r1",
            num_prompt_tokens=32,
            num_tokens=32,
            num_computed_tokens=32,
            num_preemptions=1,
        )
        assert (
            len(store.prepare_save(preempted_info, preempted_hashes, resolve_blocks))
            == 1
        )

        # When a request has both a local GPU prefix hit and a CPU offload hit,
        # lookup() only certified the CPU suffix; prepare_load() must not skip
        # offering the uncertified local prefix on subsequent prepare_save().
        local_only = BlockHash(b"local_only_0")
        mixed_hashes = [local_only, hashes[1]]
        mix_info = RequestInfo(
            request_id="r_mix",
            num_prompt_tokens=32,
            num_tokens=32,
            num_computed_tokens=0,
        )
        store.on_new_request(mix_info)
        mix_hit = store.lookup(
            mix_info, mixed_hashes, local_hit_tokens=16, max_hit_tokens=32
        )
        assert mix_hit is not None and mix_hit.num_matched_tokens == 16
        [mix_load] = store.prepare_load(
            "r_mix", GPUBlocks([GroupBlocks(0, 0, [7, 8])]), 16, 16
        )
        store.on_transfers_done(
            [
                FinishedJob(
                    TransferJob(
                        3,
                        mix_load.connector,
                        mix_load.request_id,
                        mix_load.src,
                        mix_load.dst,
                        0,
                    ),
                    True,
                )
            ]
        )
        mix_save_info = RequestInfo(
            request_id="r_mix",
            num_prompt_tokens=32,
            num_tokens=32,
            num_computed_tokens=32,
        )
        mix_saves = store.prepare_save(mix_save_info, mixed_hashes, resolve_blocks)
        assert len(mix_saves) == 1
        assert mix_saves[0].src == GPUBlocks([GroupBlocks(0, 0, [1])])
    finally:
        store.shutdown()


def test_v2_offloading_commit_pins_retention_and_option_validation(tmp_path):
    """V2 OffloadingConnector rejects non-bool/non-int options at startup,
    releases CPU commit pins on cancel_load_plan(), and reports request keys so
    cpu.retain leases cover chunks stored on a later turn."""
    sched, _ = _make_offloading_scheduler(tmp_path, {"cpu_bytes_to_use": 1 << 20})
    chunk_bytes = create_validated_cpu_spec(
        sched.vllm_config, sched.kv_cache_config
    ).kv_bytes_per_chunk
    bad_cfg = sched.vllm_config
    assert bad_cfg.kv_transfer_config is not None
    for bad_extra in ({"async_init": "false"}, {"sync_load_budget_bytes": "bad"}):
        bad_cfg.kv_transfer_config.kv_connector_extra_config = {
            "cpu_bytes_to_use": chunk_bytes,
            **bad_extra,
        }
        with pytest.raises(ValueError):
            validate_offloading_config(bad_cfg)
    bad_cfg.kv_transfer_config.kv_connector_extra_config = {
        "cpu_bytes_to_use": chunk_bytes
    }

    # 1-chunk CPU cache: a committed load plan pins the chunk against eviction
    # until cancel_load_plan() releases it.
    store = OffloadingStoreConnector(
        "OffloadingConnector", sched.vllm_config, sched.kv_cache_config
    )
    try:
        h0, h1 = [BlockHash(b"pin0")], [BlockHash(b"pin1")]
        seed = RequestInfo("seed", 16, 16, 16)
        store.on_new_request(seed)
        [s0] = store.prepare_save(seed, h0, lambda: GPUBlocks([GroupBlocks(0, 0, [1])]))
        store.on_transfers_done(
            [
                FinishedJob(
                    TransferJob(1, s0.connector, s0.request_id, s0.src, s0.dst, 1), True
                )
            ]
        )

        reader = RequestInfo("reader", 16, 16, 0)
        store.on_new_request(reader)
        assert store.lookup(reader, h0, local_hit_tokens=0, max_hit_tokens=16)

        writer = RequestInfo("writer", 16, 16, 16)
        store.on_new_request(writer)
        assert (
            store.prepare_save(writer, h1, lambda: GPUBlocks([GroupBlocks(0, 0, [2])]))
            == []
        )

        store.cancel_load_plan("reader")
        assert (
            len(
                store.prepare_save(
                    writer, h1, lambda: GPUBlocks([GroupBlocks(0, 0, [2])])
                )
            )
            == 1
        )
    finally:
        store.shutdown()

    # 2-chunk CPU cache with store_threshold=2: turn 1 carries cpu.retain and
    # finishes without storing; turn 2 stores h_ret; two later prompts cannot
    # evict h_ret because on_request_keys() registered it for the lease.
    ret_dir = tmp_path / "ret"
    ret_dir.mkdir()
    ret_sched, _ = _make_offloading_scheduler(
        ret_dir,
        {"cpu_bytes_to_use": 2 * chunk_bytes, "store_threshold": 2},
    )
    ret_store = OffloadingStoreConnector(
        "OffloadingConnector", ret_sched.vllm_config, ret_sched.kv_cache_config
    )
    try:
        next_job_id = 1

        def run_turn(
            req_id: str,
            chunk_hash: BlockHash,
            hint: KvHintsEnvelope | None = None,
        ) -> None:
            nonlocal next_job_id
            info = RequestInfo(
                request_id=req_id,
                num_prompt_tokens=16,
                num_tokens=16,
                num_computed_tokens=16,
                kv_hints=hint,
            )
            ret_store.on_new_request(info)
            specs = ret_store.prepare_save(
                info, [chunk_hash], lambda: GPUBlocks([GroupBlocks(0, 0, [1])])
            )
            specs.extend(
                ret_store.on_request_finished(
                    info, [chunk_hash], lambda: GPUBlocks([GroupBlocks(0, 0, [1])])
                )
            )
            for spec in specs:
                ret_store.on_transfers_done(
                    [
                        FinishedJob(
                            TransferJob(
                                next_job_id,
                                spec.connector,
                                spec.request_id,
                                spec.src,
                                spec.dst,
                                1,
                            ),
                            True,
                        )
                    ]
                )
                next_job_id += 1

        h_ret, h_a, h_b = (
            BlockHash(b"ret0"),
            BlockHash(b"ret_a"),
            BlockHash(b"ret_b"),
        )
        retain_hint = KvHintsEnvelope(
            "0.1",
            "t1",
            [KvHintAction("a", "cpu.retain", "1.0", {"lease_id": "s1"})],
        )
        run_turn("t1", h_ret, retain_hint)
        run_turn("t2", h_ret)
        for idx, h in enumerate((h_a, h_a, h_b, h_b), start=3):
            run_turn(f"t{idx}", h)

        probe = RequestInfo("probe", 16, 16, 0)
        ret_store.on_new_request(probe)
        hit = ret_store.lookup(probe, [h_ret], local_hit_tokens=0, max_hit_tokens=16)
        assert hit is not None and hit.num_matched_tokens == 16
        ret_store.cancel_load_plan("probe")
    finally:
        ret_store.shutdown()


def test_concurrent_shared_prefix_deduplicates_v2_cpu_load(tmp_path):
    """With V2 enabled via KVTransferConfig, Scheduler constructs KVConnectorV2
    through the V2 factory (leaving `connector=None`), and two concurrent
    requests sharing an offloaded prefix trigger only one CPU->GPU load and
    reuse the loaded GPU prefix blocks once the first request completes."""
    base, _ = _make_offloading_scheduler(tmp_path, {"cpu_bytes_to_use": 1 << 24})
    scheduler = Scheduler(
        vllm_config=base.vllm_config,
        kv_cache_config=base.kv_cache_config,
        block_size=16,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(base.vllm_config),
    )
    assert scheduler.connector is None
    assert scheduler.kv_v2 is not None
    channel, (worker,) = _open_channel(1)
    scheduler.kv_v2.bind(channel)

    try:
        [seed, req_a, req_b] = create_requests(
            num_requests=3,
            num_tokens=65,
            same_prompt=True,
            block_size=16,
            req_ids=["seed", "req_a", "req_b"],
        )
        # Seed CPU store with the 4-block (64-token) prefix, then drop GPU cache.
        scheduler.add_request(seed)
        scheduler.schedule()
        [save_job] = _recv(worker).jobs
        assert not save_job.is_load
        worker.send(JobResults([JobResult(save_job.job_id, True)]))
        _wait_for(lambda: not channel._incoming.empty())
        scheduler.apply_kv_transfer_reports()
        scheduler.finish_requests([seed.request_id], RequestStatus.FINISHED_STOPPED)
        assert scheduler.reset_prefix_cache(reset_connector=False)

        # Enqueue req_a and req_b together: only req_a starts a CPU->GPU load;
        # req_b is deferred with zero GPU blocks allocated.
        scheduler.add_request(req_a)
        scheduler.add_request(req_b)
        out1 = scheduler.schedule()
        assert out1.total_num_scheduled_tokens == 0
        assert not out1.has_pending_kv_transfers
        load_jobs = _recv(worker).jobs
        assert len(load_jobs) == 1
        assert load_jobs[0].is_load
        assert load_jobs[0].request_id == "req_a"
        assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_b.status == RequestStatus.WAITING
        assert scheduler.kv_cache_manager.get_block_ids("req_b") == ([],)

        # Complete req_a's load: next schedule promotes req_a (publishing the 4
        # GPU prefix blocks), req_b hits them locally with no second CPU load,
        # and both requests share the exact same 4 prefix GPU block IDs.
        worker.send(JobResults([JobResult(load_jobs[0].job_id, True)]))
        _wait_for(lambda: not channel._incoming.empty())
        scheduler.apply_kv_transfer_reports()
        out2 = scheduler.schedule()
        assert out2.num_scheduled_tokens == {"req_a": 1, "req_b": 1}
        assert not scheduler.kv_v2.has_pending_work()
        blocks_a = scheduler.kv_cache_manager.get_block_ids("req_a")[0]
        blocks_b = scheduler.kv_cache_manager.get_block_ids("req_b")[0]
        assert len(blocks_a) == 5 and len(blocks_b) == 5
        assert blocks_a[:4] == blocks_b[:4]
    finally:
        scheduler.shutdown()
        worker.close()
        channel.close()
