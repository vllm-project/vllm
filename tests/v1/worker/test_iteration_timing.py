# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.config.vllm as vllm_config_module
import vllm.v1.worker.iteration_timing as iteration_timing
from vllm.config import VllmConfig
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.metrics import loggers
from vllm.v1.metrics.iteration_workload import ScheduledWorkload
from vllm.v1.metrics.stats import (
    ALL_LAYERS,
    SchedulerIterationDetails,
    SchedulerStats,
)
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.iteration_timing import (
    EPWaitExchange,
    IterationTimer,
    finish_iteration_timing,
    make_iteration_timer,
    start_iteration_timing,
    time_dummy_batch,
)

pytestmark = pytest.mark.cpu_test


class FakeGpu:
    """A CUDA stream whose progress the test controls."""

    def __init__(self):
        self.now_ms = 0.0
        self.events: list[FakeEvent] = []

    def run(self, ms: float = 1.0):
        """Complete everything recorded so far, one event every `ms`."""
        for event in self.events:
            self.now_ms += ms
            event.completed_ms = self.now_ms
        self.events.clear()


class FakeEvent:
    gpu: FakeGpu

    def __init__(self, enable_timing=False):
        self.completed_ms = None

    def record(self):
        self.gpu.events.append(self)

    def query(self):
        return self.completed_ms is not None

    def elapsed_time(self, end):
        if self.completed_ms is None or end.completed_ms is None:
            raise RuntimeError("Both events must be completed")
        return end.completed_ms - self.completed_ms


class FakeAsyncOutput(AsyncModelRunnerOutput):
    def get_output(self):
        return ModelRunnerOutput(req_ids=[])

    def get_kv_connector_output(self):
        return "kv output"


class FakeWorker:
    def __init__(self):
        self.iteration_timer = IterationTimer()
        self.fail_next_step = False

    @start_iteration_timing
    def execute_model(self, scheduler_output):
        return None

    @finish_iteration_timing
    def sample_tokens(self):
        if self.fail_next_step:
            self.fail_next_step = False
            return None  # as when execute_model failed
        return FakeAsyncOutput()

    @time_dummy_batch
    def execute_dummy_batch(self):
        pass

    def step(self, num_tokens=1, timed=True):
        """Run one iteration and return the records its output carries."""
        details = IterationDetails(num_decode_tokens=num_tokens) if timed else None
        self.execute_model(SimpleNamespace(iteration_details=details))
        output = self.sample_tokens()
        return output and output.get_output().iteration_records

    def completed(self):
        """Let the GPU catch up and return the records the next reply carries."""
        FakeEvent.gpu.run()
        return self.iteration_timer.take_ready()


@pytest.fixture
def gpu(monkeypatch):
    gpu = FakeEvent.gpu = FakeGpu()
    monkeypatch.setattr(iteration_timing, "torch", SimpleNamespace(Event=FakeEvent))
    return gpu


def test_record_rides_a_later_output_once_its_gpu_work_completes(gpu):
    worker = FakeWorker()

    # The step's own end event follows its output, so it is still pending.
    assert worker.step(num_tokens=3) == []
    assert worker.step(num_tokens=5) == []
    gpu.run(ms=4.0)

    first, second = worker.step()
    assert (first.iteration_index, first.num_generation_tokens) == (0, 3)
    assert (second.iteration_index, second.num_generation_tokens) == (1, 5)
    assert first.elapsed_ms == 4.0 and not first.is_dummy


def test_record_carries_the_scheduled_workload(gpu):
    worker = FakeWorker()
    workload = ScheduledWorkload(sum_decode_kv_tokens=7)
    details = IterationDetails(num_decode_tokens=1, scheduled_workload=workload)

    worker.execute_model(SimpleNamespace(iteration_details=details))
    worker.sample_tokens()
    worker.execute_dummy_batch()
    step, dummy = worker.completed()

    assert step.scheduled_workload is workload
    assert dummy.is_dummy and dummy.scheduled_workload is None


def test_dummy_batches_are_timed_and_return_earlier_records(gpu):
    worker = FakeWorker()

    assert worker.step(num_tokens=3) == []
    assert worker.execute_dummy_batch() == []
    gpu.run()
    step, dummy = worker.execute_dummy_batch()
    assert (step.iteration_index, step.num_generation_tokens) == (0, 3)
    assert (dummy.iteration_index, dummy.is_dummy) == (1, True)
    assert worker.execute_dummy_batch() == []  # the previous one is still pending


def test_only_iterations_that_finish_with_a_snapshot_are_timed(gpu):
    worker = FakeWorker()

    worker.fail_next_step = True
    assert worker.step() is None  # execute_model failed
    assert worker.step(timed=False) == []  # no scheduling snapshot
    # A step that schedules no tokens has no sample_tokens call.
    worker.execute_model(SimpleNamespace(iteration_details=IterationDetails()))
    assert worker.completed() == []

    # None of these stops later iterations from being timed.
    worker.step(num_tokens=2)
    assert [record.num_generation_tokens for record in worker.completed()] == [2]


def test_failed_timing_read_drops_the_record_not_the_step(gpu, monkeypatch):
    worker = FakeWorker()
    worker.step()
    gpu.run()

    def broken_read(self, end):
        raise RuntimeError("CUDA error")

    with monkeypatch.context() as patch:
        patch.setattr(FakeEvent, "elapsed_time", broken_read)
        assert worker.step() == []

    # Later records are unaffected.
    assert [record.iteration_index for record in worker.completed()] == [1]


def test_failed_event_recording_drops_the_record_not_the_step(gpu, monkeypatch):
    def broken_event_call(self):
        raise RuntimeError("CUDA error")

    worker = FakeWorker()
    warning = Mock()
    monkeypatch.setattr(iteration_timing.logger, "warning_once", warning)
    scheduler_output = SimpleNamespace(iteration_details=IterationDetails())

    with monkeypatch.context() as patch:
        patch.setattr(FakeEvent, "record", broken_event_call)
        worker.execute_model(scheduler_output)  # no start event
    assert isinstance(worker.sample_tokens(), FakeAsyncOutput)

    worker.execute_model(scheduler_output)
    with monkeypatch.context() as patch:
        patch.setattr(FakeEvent, "record", broken_event_call)
        assert isinstance(worker.sample_tokens(), FakeAsyncOutput)  # no end event
        assert worker.execute_dummy_batch() == []  # neither event
    assert worker.completed() == []

    # Later iterations are timed again; the three dropped ones keep their index.
    assert warning.called
    worker.step(num_tokens=2)
    (record,) = worker.completed()
    assert (record.iteration_index, record.num_generation_tokens) == (3, 2)


def test_untimed_worker_is_untouched():
    worker = FakeWorker()
    worker.iteration_timer = None

    assert isinstance(worker.sample_tokens(), FakeAsyncOutput)
    assert worker.execute_dummy_batch() is None


def test_output_carrying_records_keeps_its_kv_connector_output(gpu):
    worker = FakeWorker()
    worker.step()
    gpu.run()
    worker.execute_model(SimpleNamespace(iteration_details=IterationDetails()))

    assert worker.sample_tokens().get_kv_connector_output() == "kv output"


def test_only_the_output_rank_times_iterations():
    parallel_config = SimpleNamespace(
        world_size=8, tensor_parallel_size=2, prefill_context_parallel_size=1
    )
    config = SimpleNamespace(gpu_iteration_timing=True, parallel_config=parallel_config)
    executor = SimpleNamespace(world_size=8, parallel_config=parallel_config)
    output_rank = MultiprocExecutor._get_output_rank(executor)

    timed = [rank for rank in range(8) if make_iteration_timer(config, rank)]
    assert timed == [output_rank]

    config.gpu_iteration_timing = False
    assert make_iteration_timer(config, output_rank) is None


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"flag": False}, False),
        ({"device_type": "cpu"}, False),
        ({"runner_type": "pooling"}, False),
        ({"is_mm_encoder_only": True}, False),
        ({"backend": "uni"}, True),
        ({"backend": "ray"}, False),
        # The frontend then logs no iteration details.
        ({"api_servers": 2}, False),
        # But with DP+EP Prometheus records the EP waits.
        ({"api_servers": 2, "dp": 2, "ep": True}, True),
        # The in-process engine does not publish the records of dummy batches.
        ({"multiprocessing": False}, False),
    ],
)
def test_gpu_iteration_timing_conditions(change, expected, monkeypatch):
    case = {
        "flag": True,
        "device_type": "cuda",
        "runner_type": "generate",
        "is_mm_encoder_only": False,
        "backend": "mp",
        "api_servers": 1,
        "dp": 1,
        "ep": False,
        "multiprocessing": True,
    } | change
    # Not through the environment: an engine created earlier in this process
    # may have cached it.
    monkeypatch.setattr(
        vllm_config_module,
        "envs",
        SimpleNamespace(VLLM_ENABLE_V1_MULTIPROCESSING=case["multiprocessing"]),
    )
    config = SimpleNamespace(
        observability_config=SimpleNamespace(
            enable_logging_iteration_details=case["flag"]
        ),
        device_config=SimpleNamespace(device_type=case["device_type"]),
        model_config=SimpleNamespace(runner_type=case["runner_type"]),
        is_mm_encoder_only=case["is_mm_encoder_only"],
        parallel_config=SimpleNamespace(
            distributed_executor_backend=case["backend"],
            _api_process_count=case["api_servers"],
            data_parallel_size=case["dp"],
            enable_expert_parallel=case["ep"],
        ),
    )

    assert VllmConfig.gpu_iteration_timing.fget(config) is expected  # type: ignore[attr-defined]  # property


def test_logger_logs_every_iteration_record(gpu, monkeypatch):
    worker = FakeWorker()
    worker.step(num_tokens=3)
    worker.step(num_tokens=5)
    stats = SchedulerStats(iteration_records=worker.completed())
    info = Mock()
    monkeypatch.setattr(loggers.logger, "info", info)
    stat_logger = SimpleNamespace(
        kv_cache_device="GPU", _log_prefix_for_engine=lambda engine_idx: ""
    )
    stat_logger._log_iteration = lambda *args: loggers.LoggingStatLogger._log_iteration(
        stat_logger, *args
    )

    loggers.LoggingStatLogger._log_iteration_details(stat_logger, stats, 0)

    assert [call.args[2:7] for call in info.call_args_list] == [
        (0, 0, 0, 0, 3),
        (1, 0, 0, 0, 5),
    ]


class FakeCollectiveTimer:
    """Reports `ns` in dispatch and half of it in combine for every iteration,
    microbatch and layer type."""

    def __init__(
        self, ns, num_layers, timed_layers, microbatches=1, layer_types=(ALL_LAYERS,)
    ):
        self.ns, self.timed_layers = ns, timed_layers
        self.num_layers = [num_layers] * len(layer_types)
        self.microbatches, self.layer_types = microbatches, layer_types
        self.resets = 0

    def reset(self):
        self.resets += 1

    def snapshot(self):
        rows = [[self.ns, self.ns // 2, self.timed_layers, 0]] * len(self.layer_types)
        return SimpleNamespace(tolist=lambda: [rows] * self.microbatches)


def test_record_carries_the_ep_collective_time(gpu):
    worker = FakeWorker()
    # 1 ms dispatch and 0.5 ms combine over the sampled layers, 48 layers
    # sampled as 6
    timer = FakeCollectiveTimer(1_000_000, num_layers=48, timed_layers=6)
    worker.iteration_timer.ep_collective_timer = timer

    worker.step()
    worker.execute_dummy_batch()
    real, dummy = worker.completed()

    assert real.ep_dispatch_ms == dummy.ep_dispatch_ms == {ALL_LAYERS: 8.0}
    assert real.ep_combine_ms == dummy.ep_combine_ms == {ALL_LAYERS: 4.0}
    assert timer.resets == 2


def test_record_scales_each_layer_type_by_its_layer_count(gpu):
    worker = FakeWorker()
    timer = FakeCollectiveTimer(
        1_000_000, 0, timed_layers=2, layer_types=("linear_attention", "full_attention")
    )
    timer.num_layers = [36, 12]
    worker.iteration_timer.ep_collective_timer = timer
    worker.step()
    (record,) = worker.completed()
    assert record.ep_dispatch_ms == {"linear_attention": 18.0, "full_attention": 6.0}


def test_microbatch_ep_collective_times_add_up(gpu):
    worker = FakeWorker()
    worker.iteration_timer.ep_collective_timer = FakeCollectiveTimer(
        1_000_000, num_layers=48, timed_layers=6, microbatches=2
    )
    worker.step()
    (record,) = worker.completed()
    assert record.ep_dispatch_ms == {ALL_LAYERS: 16.0}
    assert record.ep_combine_ms == {ALL_LAYERS: 8.0}


def test_iteration_without_timed_layers_has_no_ep_collective_time(gpu):
    worker = FakeWorker()
    worker.iteration_timer.ep_collective_timer = FakeCollectiveTimer(
        0, num_layers=48, timed_layers=0
    )
    worker.step()
    (record,) = worker.completed()
    assert record.ep_dispatch_ms is None and record.ep_combine_ms is None


def test_record_without_expert_parallelism_has_no_ep_collective_time(gpu):
    worker = FakeWorker()
    worker.step()
    (record,) = worker.completed()
    assert record.ep_dispatch_ms is None and record.ep_combine_ms is None


def ep_record(dispatch_ms, combine_ms):
    """Times of a model with one layer type, or per type as dicts."""
    if not isinstance(dispatch_ms, dict):
        dispatch_ms, combine_ms = {ALL_LAYERS: dispatch_ms}, {ALL_LAYERS: combine_ms}
    return SchedulerIterationDetails(
        iteration_index=0,
        num_ctx_requests=0,
        num_ctx_tokens=0,
        num_generation_requests=0,
        num_generation_tokens=0,
        ep_dispatch_ms=dispatch_ms,
        ep_combine_ms=combine_ms,
    )


def dp_sync(ranks):
    """One DP all-reduce over the exchange rows of every rank.

    A rank given as None does not share EP times.
    """
    sharing = [exchange for exchange in ranks if exchange is not None]
    num_rows = EPWaitExchange.num_rows(len(sharing[0].layer_types))
    rows = torch.zeros(num_rows, len(ranks), dtype=torch.int32)
    for rank, exchange in enumerate(ranks):
        own = torch.zeros_like(rows)
        if exchange is None:
            EPWaitExchange.share_nothing(own[:, rank])
        else:
            exchange.share(own[:, rank])
        rows += own
    for rank, exchange in enumerate(ranks):
        if exchange is not None:
            exchange.receive(rows.clone(), rank)


def waits(exchange):
    """Dispatch and combine waits of a model with one layer type."""
    records = exchange.take_finished()
    pairs = [(r.ep_dispatch_wait_ms, r.ep_combine_wait_ms) for r in records]
    return [tuple(w and w[ALL_LAYERS] for w in pair) for pair in pairs]


def make_exchange(layer_types=(ALL_LAYERS,)):
    return EPWaitExchange(layer_types)


def test_ep_wait_is_the_time_above_the_fastest_rank():
    ranks = [make_exchange() for _ in range(3)]
    for exchange, times in zip(ranks, [(10.0, 2.0), (3.0, 5.0), (4.0, 1.5)]):
        exchange.add(1, ep_record(*times))
    dp_sync(ranks)
    assert [waits(r) for r in ranks] == [[(7.0, 0.5)], [(0.0, 3.5)], [(1.0, 0.0)]]


def test_ep_max_wait_counts_a_shared_wait_once():
    ranks = [make_exchange() for _ in range(3)]
    for exchange, times in zip(ranks, [(4.0, 2.0), (4.0, 5.0), (1.0, 1.5)]):
        exchange.add(1, ep_record(*times))
    dp_sync(ranks)
    (record,) = ranks[0].take_finished()
    # Ranks 0 and 1 both waited 3 ms in dispatch for rank 2.
    assert record.ep_dispatch_max_wait_ms == {ALL_LAYERS: 3.0}
    assert record.ep_combine_max_wait_ms == {ALL_LAYERS: 3.5}
    assert ranks[1].take_finished()[0].ep_dispatch_max_wait_ms is None


def test_ep_wait_leaves_out_a_rank_that_shares_nothing():
    """A rank without an exchange holds no record back, and the first rank
    that shares records the longest wait."""
    ranks = [None, make_exchange(), make_exchange()]
    for exchange, times in zip(ranks[1:], [(4.0, 2.0), (1.0, 5.0)]):
        exchange.add(1, ep_record(*times))
    dp_sync(ranks)
    first, second = (r.take_finished()[0] for r in ranks[1:])
    assert first.ep_dispatch_wait_ms == {ALL_LAYERS: 3.0}
    assert first.ep_dispatch_max_wait_ms == {ALL_LAYERS: 3.0}
    assert second.ep_combine_wait_ms == {ALL_LAYERS: 3.0}
    assert second.ep_dispatch_max_wait_ms is None


def test_ep_wait_waits_for_every_rank_to_finish_the_iteration():
    ranks = [make_exchange() for _ in range(2)]
    ranks[0].add(1, ep_record(2.0, 1.0))
    dp_sync(ranks)
    assert waits(ranks[0]) == []

    ranks[1].add(1, ep_record(1.0, 1.0))
    dp_sync(ranks)
    assert [waits(r) for r in ranks] == [[(1.0, 0.0)], [(0.0, 0.0)]]


def test_ep_wait_skips_an_iteration_a_rank_lost():
    ranks = [make_exchange() for _ in range(2)]
    ranks[0].add(1, ep_record(2.0, 1.0))
    for exchange in ranks:
        exchange.add(2, ep_record(3.0, 1.0))
    dp_sync(ranks)
    # Rank 1 lost iteration 1, so rank 0 reports it without a wait.
    assert waits(ranks[0]) == [(None, None)]
    dp_sync(ranks)
    assert [waits(r) for r in ranks] == [[(0.0, 0.0)], [(0.0, 0.0)]]


def test_ep_wait_drains_a_backlog():
    ranks = [make_exchange() for _ in range(2)]
    for exchange in ranks:
        for dp_sync_number in (1, 2, 3):
            exchange.add(dp_sync_number, ep_record(1.0, 1.0))
    dp_sync(ranks)
    assert len(waits(ranks[0])) == EPWaitExchange.SLOTS


def test_ep_wait_ranks_agree_on_the_sync_number_after_a_restart():
    ranks = [make_exchange() for _ in range(2)]
    ranks[0].num_syncs = 100  # rank 1 restarted and counts from 0
    ranks[0].add(100, ep_record(2.0, 1.0))
    dp_sync(ranks)
    assert ranks[0].num_syncs == ranks[1].num_syncs == 101
    for exchange, times in zip(ranks, [(3.0, 1.0), (1.0, 1.0)]):
        exchange.add(exchange.num_syncs, ep_record(*times))
    # Rank 1 never had iteration 100, so it goes out without a wait, and 101
    # matches once both ranks share it first.
    dp_sync(ranks)
    dp_sync(ranks)
    assert [waits(r) for r in ranks] == [[(None, None), (2.0, 0.0)], [(0.0, 0.0)]]


def test_ep_wait_backlog_is_bounded():
    rank = make_exchange()
    for dp_sync_number in range(EPWaitExchange.MAX_UNSHARED + 1):
        rank.add(dp_sync_number, ep_record(1.0, 1.0))
    assert waits(rank) == [(None, None)]


def test_ep_wait_is_per_layer_type():
    """Rank 0 is slow in linear attention layers and rank 1 in full attention
    layers, which summed times would hide."""
    layer_types = ("linear_attention", "full_attention")
    ranks = [make_exchange(layer_types=layer_types) for _ in range(2)]
    ranks[0].add(1, ep_record({"linear_attention": 5.0, "full_attention": 1.0}, {}))
    ranks[1].add(1, ep_record({"linear_attention": 1.0, "full_attention": 3.0}, {}))
    dp_sync(ranks)
    assert [r.take_finished()[0].ep_dispatch_wait_ms for r in ranks] == [
        {"linear_attention": 4.0, "full_attention": 0.0},
        {"linear_attention": 0.0, "full_attention": 2.0},
    ]
