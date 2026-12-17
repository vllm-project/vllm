# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling and fault-tolerance status."""

import asyncio
import queue
from collections import deque
from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq
from torch.distributed import HashStore, PrefixStore

from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.distributed.utils import init_gloo_process_group
from vllm.utils.network_utils import get_open_zmq_ipc_path
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import FT_STATUS_CALL_ID
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.executor import Executor
from vllm.v1.fault_tolerance.engine_core_sentinel import (
    EngineCoreSentinel,
    FaultTolerancePause,
)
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


def _failing_collective_rpc(*args, **kwargs):
    raise RuntimeError("workers failed")


@pytest.mark.parametrize(
    ("collective_rpc", "after_round"),
    [
        (
            lambda *args, **kwargs: [],
            [("healthy", [1], 2), ("diagnosing", [1], 2), ("unhealthy", [1], 2)],
        ),
        (
            _failing_collective_rpc,
            [("dead", [], 2), ("dead", [], 2)],
        ),
    ],
    ids=["vote-passed", "vote-failed"],
)
def test_status_reports_committed_membership(collective_rpc, after_round):
    """Every status push reports the removed DP ranks and the initial DP size.
    Rank 0 of 2 removes rank 1 in a real one-member round (store check-in, gloo
    group rebuild, vote), then faults again. A failed vote pushes DEAD with the
    previous ranks."""
    store = HashStore()
    engine = SimpleNamespace(
        engine_index=0,
        model_executor=SimpleNamespace(collective_rpc=collective_rpc),
        scheduler=SimpleNamespace(
            running=[], kv_cache_manager=None, finish_requests=lambda *_: []
        ),
        _send_abort_outputs=lambda _: None,
        batch_queue=None,
        output_queue=queue.Queue(),
        dp_store=store,
        dp_group=init_gloo_process_group(
            PrefixStore("dp", store), 0, 1, timedelta(seconds=30)
        ),
        ignore_start_dp_wave=False,
    )
    parallel_config = ParallelConfig(data_parallel_size=2)
    sentinel = EngineCoreSentinel(engine, parallel_config)
    # An elastic EP resize rewrites this config in place; the FT rank space stays.
    parallel_config.data_parallel_size = 4
    params = {"removed_dp_ranks": [1]}
    order = {"instruction": "scale_down", "params": params, "request_id": "r1"}

    sentinel.on_fault(FaultTolerancePause())
    sentinel.handle_command(0, 1, order)
    sentinel.on_fault(FaultTolerancePause())

    queued = engine.output_queue
    utilities = [queued.get_nowait()[1].utility_output for _ in range(queued.qsize())]
    pushes = [u.result.result for u in utilities if u.call_id == FT_STATUS_CALL_ID]
    keys = ("status", "removed_dp_ranks", "initial_dp_size")
    assert [tuple(push.get(key) for key in keys) for push in pushes] == [
        ("diagnosing", [], 2),
        ("unhealthy", [], 2),
        *after_round,
    ]


def test_status_accumulates_removed_ranks_across_scale_downs(monkeypatch):
    """Back-to-back scale_downs accumulate: DP4 removes rank 2, then rank 1, and
    a rejected third round leaves both in place. A sentinel that kept only the
    last round's ranks would report [1] instead of [1, 2]."""
    store = HashStore()
    engine = SimpleNamespace(
        engine_index=0,
        model_executor=SimpleNamespace(collective_rpc=lambda *args, **kwargs: []),
        scheduler=SimpleNamespace(
            running=[], kv_cache_manager=None, finish_requests=lambda *_: []
        ),
        _send_abort_outputs=lambda _: None,
        batch_queue=None,
        output_queue=queue.Queue(),
        dp_store=store,
        dp_group=init_gloo_process_group(
            PrefixStore("dp", store), 0, 1, timedelta(seconds=30)
        ),
        ignore_start_dp_wave=False,
    )
    sentinel = EngineCoreSentinel(engine, ParallelConfig(data_parallel_size=4))
    # Peers are not running: keep the one-member gloo group for the vote and
    # check the other survivors into each round by hand.
    monkeypatch.setattr(sentinel, "_reinit_engine_groups", lambda *args: None)

    def scale_down(request_id: str, removed: list[int], peers: int) -> None:
        for peer in range(1, peers + 1):
            store.set(f"ft_round_member_{request_id}_{peer}", b"1")
        sentinel.on_fault(FaultTolerancePause())
        order = {
            "instruction": "scale_down",
            "params": {"removed_dp_ranks": removed},
            "request_id": request_id,
        }
        sentinel.handle_command(0, 1, order)

    scale_down("r1", [2], peers=2)  # survivors 0, 1, 3
    scale_down("r2", [1], peers=1)  # survivors 0, 3
    scale_down("r3", [2], peers=1)  # rejected: rank 2 is already removed

    queued = engine.output_queue
    outputs = [queued.get_nowait()[1].utility_output for _ in range(queued.qsize())]
    pushes = [u.result.result for u in outputs if u.call_id == FT_STATUS_CALL_ID]
    assert [(p["status"], p["removed_dp_ranks"]) for p in pushes] == [
        ("diagnosing", []),
        ("unhealthy", []),
        ("healthy", [2]),
        ("diagnosing", [2]),
        ("unhealthy", [2]),
        ("healthy", [1, 2]),
        ("diagnosing", [1, 2]),
        ("unhealthy", [1, 2]),
    ]
    assert {p["initial_dp_size"] for p in pushes} == {4}


def test_status_reports_membership_before_first_push():
    """A new front end reports both fields before its engine pushes a status."""
    parallel_config = ParallelConfig(
        data_parallel_size=2,
        data_parallel_rank=1,
        data_parallel_external_lb=True,
        enable_fault_tolerance=True,
    )
    addresses = {
        "input_address": get_open_zmq_ipc_path(),
        "output_address": get_open_zmq_ipc_path(),
    }
    with zmq.Context() as ctx, ctx.socket(zmq.DEALER) as engine:
        # Stands in for the engine process of DP rank 1: it sends a ready message.
        engine.setsockopt(zmq.IDENTITY, (1).to_bytes(2, "little"))
        engine.setsockopt(zmq.LINGER, 0)
        engine.connect(addresses["input_address"])
        engine.send(b"")
        client = EngineCoreClient.make_async_mp_client(
            VllmConfig(parallel_config=parallel_config), Executor, False, addresses
        )
        status = asyncio.run(client.get_status())
        client.shutdown()

    assert status["engines"] == [
        {"id": 1, "status": "healthy", "removed_dp_ranks": [], "initial_dp_size": 2}
    ]
