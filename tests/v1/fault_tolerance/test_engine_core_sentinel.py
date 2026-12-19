# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

import queue
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.config import ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.fault_tolerance.engine_core_sentinel import (
    FT_UTILITY_METHOD,
    EngineCoreSentinel,
)
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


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


def _make_sentinel(batch_queue: deque) -> tuple[EngineCoreSentinel, MagicMock]:
    scheduler = MagicMock()
    sentinel = EngineCoreSentinel.__new__(EngineCoreSentinel)
    sentinel.engine = SimpleNamespace(
        batch_queue=batch_queue, scheduler=scheduler, deferred_step=None
    )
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


# Results of test_handle_command_refuses_stale_orders other than a stale refusal:
# a healthy engine refuses a retry because of its status, and accepts a pause.
REFUSED_BY_STATUS = "status is HEALTHY"
PAUSED = None


@pytest.mark.parametrize(
    "steps",
    [
        # Without any pair, orders are not fenced.
        [("retry", None, REFUSED_BY_STATUS), ("retry", None, REFUSED_BY_STATUS)],
        # In one epoch, an equal number passes and a higher one raises the bar,
        # even when a later check refuses the order; a refused number does not
        # lower it.
        [
            ("retry", (5, 1), REFUSED_BY_STATUS),
            ("retry", (5, 1), REFUSED_BY_STATUS),
            ("retry", (5, 3), REFUSED_BY_STATUS),
            ("retry", (5, 2), (5, 3)),
            ("retry", (5, 2), (5, 3)),
        ],
        # A higher epoch passes whatever its number, so a new leader may
        # restart its numbers; a lower epoch is refused whatever its number.
        [
            ("retry", (5, 9), REFUSED_BY_STATUS),
            ("retry", (6, 1), REFUSED_BY_STATUS),
            ("retry", (5, 10), (6, 1)),
        ],
        # Once a pair is seen, an order without one, or with only half of one,
        # is stale and does not reset the bar.
        [
            ("retry", (5, 1), REFUSED_BY_STATUS),
            ("retry", (5, None), (5, 1)),
            ("retry", None, (5, 1)),
            ("retry", None, (5, 1)),
            ("retry", (4, 9), (5, 1)),
        ],
        # Pauses and recovery rounds share one counter. A pause numbered 3
        # arrives after the round numbered 4: it is refused and leaves the
        # engine healthy, so a pause numbered 4 can still pause it.
        [
            ("retry", (5, 4), REFUSED_BY_STATUS),
            ("pause", (5, 3), (5, 4)),
            ("pause", (5, 4), PAUSED),
        ],
    ],
    ids=["no-pair", "rising-seq", "new-epoch", "missing-pair", "late-pause"],
)
def test_handle_command_refuses_stale_orders(steps):
    """Send each step's order through the client-to-engine utility-call
    encoding, as AsyncMPClient and EngineCoreProc do, and check its result:
    refused as stale against the given bar, refused by a later check with the
    given reason, or PAUSED."""
    engine = SimpleNamespace(
        engine_index=0,
        model_executor=SimpleNamespace(),
        input_queue=queue.Queue(),
        output_queue=queue.Queue(),
    )
    sentinel = EngineCoreSentinel(engine, ParallelConfig())
    encoder, decoder = MsgpackEncoder(), MsgpackDecoder()
    for instruction, pair, expected in steps:
        epoch, seq = pair or (None, None)
        order = FaultToleranceRequest(
            instruction=instruction,
            params={},
            request_id="r",
            ft_orchestrator_epoch=epoch,
            ft_request_seq=seq,
        )
        frames = encoder.encode((0, 0, FT_UTILITY_METHOD, (order,)))
        client_idx, call_id, _, args = decoder.decode(frames)
        sentinel.handle_command(client_idx, call_id, args[0])

        if expected is PAUSED:
            # A pause pushes the new engine status before its result.
            _, outputs = engine.output_queue.get_nowait()
            assert outputs.utility_output.result.result["status"] == "diagnosing"
        _, outputs = engine.output_queue.get_nowait()
        result = outputs.utility_output.result.result
        assert result["success"] == (expected is PAUSED)
        if isinstance(expected, tuple):
            assert (
                f"stale order (ft_orchestrator_epoch={epoch}, "
                f"ft_request_seq={seq}), expected at least {expected}"
            ) in result["reason"]
        elif expected is not PAUSED:
            assert expected in result["reason"]
