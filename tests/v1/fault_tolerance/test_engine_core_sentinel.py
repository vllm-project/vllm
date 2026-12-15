# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm.distributed.kv_transfer.kv_connector.channel import (
    KVConnectorChannelReceiver,
    KVConnectorChannelSender,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVConnectorOutput,
    KVOutputAggregator,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine.core import EngineCore
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.outputs import ModelRunnerOutput


def _model_output(kv_connector_output: KVConnectorOutput | None) -> ModelRunnerOutput:
    output = ModelRunnerOutput(req_ids=[])
    output.kv_connector_output = kv_connector_output
    return output


def _done_future(result=None, exception=None) -> Future:
    future: Future = Future()
    if exception is not None:
        future.set_exception(exception)
    else:
        future.set_result(result)
    return future


def _make_sentinel(
    batch_queue: deque, kv_channel: KVConnectorChannelReceiver | None = None
) -> tuple[EngineCoreSentinel, MagicMock]:
    engine = EngineCore.__new__(EngineCore)
    engine.batch_queue = batch_queue
    engine.scheduler = scheduler = MagicMock()
    engine.deferred_step = None
    engine.kv_channel = kv_channel
    sentinel = EngineCoreSentinel.__new__(EngineCoreSentinel)
    sentinel.engine = engine
    return sentinel, scheduler


def test_drain_batch_queue_surfaces_kv_connector_output():
    """Pre-fault KV output must reach the scheduler, not be lost on clear."""
    kv_output = KVConnectorOutput(finished_sending={"req1"})
    batch_queue = deque([(_done_future(_model_output(kv_output)), None, None)])
    sentinel, scheduler = _make_sentinel(batch_queue)

    sentinel._drain_batch_queue()

    assert not batch_queue
    scheduler.update_from_output.assert_called_once()
    sched_output, model_output = scheduler.update_from_output.call_args[0]
    assert isinstance(sched_output, SchedulerOutput)
    assert sched_output.num_scheduled_tokens == {}
    assert model_output.kv_connector_output is kv_output


def test_drain_batch_queue_applies_the_reports_its_outputs_name():
    """Workers send transfer results through the connector channel and a step
    output only names them; the drain must apply them like a step does."""
    engine_id = b"engine-core"
    sender = KVConnectorChannelSender(0, engine_id, local_only=True)
    kv_channel = KVConnectorChannelReceiver(
        [sender.address], engine_id, KVOutputAggregator(expected_finished_count=1)
    )
    try:
        sender.send(KVConnectorOutput(finished_sending={"req1"}), step_bound=True)
        kv_output = KVConnectorOutput(kv_report_fence=sender.fence)
        batch_queue = deque([(_done_future(_model_output(kv_output)), None, None)])
        sentinel, scheduler = _make_sentinel(batch_queue, kv_channel)

        sentinel._drain_batch_queue()

        _, model_output = scheduler.update_from_output.call_args[0]
        assert model_output.kv_connector_output.finished_sending == {"req1"}
    finally:
        kv_channel.close()
        sender.close()


def test_drain_batch_queue_drops_failures_and_empty_outputs():
    """Failed futures and empty KV outputs are dropped without scheduler calls."""
    batch_queue = deque(
        [
            (_done_future(exception=RuntimeError("boom")), None, None),
            (_done_future(_model_output(None)), None, None),
            (_done_future(_model_output(KVConnectorOutput())), None, None),
        ]
    )
    sentinel, scheduler = _make_sentinel(batch_queue)

    sentinel._drain_batch_queue()

    assert not batch_queue
    scheduler.update_from_output.assert_not_called()


def test_drain_batch_queue_clears_deferred_step():
    """A step deferred before the fault would block all further scheduling."""
    sentinel, _ = _make_sentinel(deque())
    sentinel.engine.deferred_step = (SchedulerOutput.make_empty(), Future())

    sentinel._drain_batch_queue()

    assert sentinel.engine.deferred_step is None


def test_clear_contaminated_blocks_evicts_in_flight_range():
    """Contaminated non-null in-flight blocks are evicted via KVCacheManager."""
    kv_cache_manager = MagicMock()
    kv_cache_manager.get_block_ids.return_value = ([1, 2, 3, 4], [0, 5])
    kv_cache_manager.group_block_sizes = (16, 32)
    req_in_flight = SimpleNamespace(
        request_id="req1", num_in_flight_tokens=16, num_computed_tokens=48
    )
    req_idle = SimpleNamespace(
        request_id="req2", num_in_flight_tokens=0, num_computed_tokens=32
    )
    sentinel, scheduler = _make_sentinel(deque())
    scheduler.kv_cache_manager = kv_cache_manager
    scheduler.running = [req_in_flight, req_idle]

    sentinel._clear_contaminated_blocks()

    kv_cache_manager.get_block_ids.assert_called_once_with("req1")
    kv_cache_manager.evict_blocks.assert_called_once_with({3, 5})
