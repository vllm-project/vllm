# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

from collections import deque
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch.distributed as dist

from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE,
    make_hisparse_kv_cache_manager,
    make_request,
    sha256,
)
from vllm.config import ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineStatusType
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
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
    engine = SimpleNamespace(
        engine_index=0,
        batch_queue=batch_queue,
        scheduler=scheduler,
        deferred_step=None,
        model_executor=MagicMock(failure_callback=None, is_failed=False),
        dp_group=object(),
        output_queue=Queue(),
    )
    config = ParallelConfig(
        data_parallel_size=2, _data_parallel_master_port_list=[29500]
    )
    sentinel = EngineCoreSentinel(engine, config)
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
    kv_cache_manager.evict_blocks_by_group.assert_called_once_with([{3}, {5}])


@pytest.mark.parametrize("executor_failed", [False, True])
def test_recovery_cannot_resurrect_dead_executor(executor_failed):
    sentinel, _ = _make_sentinel(deque())
    sentinel.status_type = EngineStatusType.UNHEALTHY
    sentinel.resumed.clear()
    if executor_failed:
        cast(MagicMock, sentinel.engine.model_executor).is_failed = True
    else:
        sentinel.on_executor_failed()

    with pytest.raises(
        RuntimeError, match="Executor failed before recovery could complete"
    ):
        sentinel._mark_healthy(FaultToleranceRequest("retry", {}))

    assert sentinel.status_type == EngineStatusType.DEAD
    assert not sentinel.resumed.is_set()
    _, outputs = sentinel.engine.output_queue.get_nowait()
    assert outputs.utility_output.result.result["status"] == "dead"


@pytest.mark.parametrize(
    ("local_error", "vote_error", "terminal"),
    [
        (RuntimeError("worker failed"), TimeoutError("vote timed out"), False),
        (None, TimeoutError("vote timed out"), False),
        (None, None, True),
    ],
)
def test_recovery_vote_preserves_failure_context(
    monkeypatch, local_error, vote_error, terminal
):
    sentinel, _ = _make_sentinel(deque())
    sentinel.status_type = EngineStatusType.UNHEALTHY
    sentinel.resumed.clear()
    monkeypatch.setattr(sentinel, "_reinit_groups", lambda _: None)
    executor = cast(MagicMock, sentinel.engine.model_executor)
    executor.collective_rpc.side_effect = local_error

    def vote(success, **kwargs):
        if vote_error is not None:
            raise vote_error
        success.zero_()

    monkeypatch.setattr(dist, "all_reduce", vote)
    error = (
        local_error or vote_error or RuntimeError("Recovery rejected by another engine")
    )
    instruction = "scale_down" if terminal else "retry"
    with pytest.raises(type(error), match=str(error)) as exc_info:
        sentinel._recover_and_vote(FaultToleranceRequest(instruction, {}), terminal)

    if local_error is not None or vote_error is not None:
        assert exc_info.value is error
    if terminal:
        _, outputs = sentinel.engine.output_queue.get_nowait()
        assert outputs.utility_output.result.result["status"] == "dead"
        assert sentinel.fault_info == "Recovery failed; full restart required"
    else:
        assert sentinel.status_type == EngineStatusType.UNHEALTHY
    assert not sentinel.resumed.is_set()


def _hisparse_sentinel(manager, request, num_in_flight_tokens: int):
    request.num_computed_tokens = request.num_tokens
    request.num_in_flight_tokens = num_in_flight_tokens
    sentinel, scheduler = _make_sentinel(deque())
    scheduler.kv_cache_manager = manager
    scheduler.running = [request]
    return sentinel


def _add_hisparse_request(manager, name: str, num_blocks: int):
    """Allocate a request and publish its host blocks to the prefix cache."""
    init_none_hash(sha256)
    offset = 1000 * ord(name)
    tokens = list(range(offset, offset + num_blocks * HISPARSE_BLOCK_SIZE))
    request = make_request(name, tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert manager.allocate_slots(request, len(tokens)) is not None
    coordinator = get_hisparse_coordinator(manager)
    coordinator.advance_scheduled([(name, len(tokens))])
    command = coordinator.build_transfer_command()
    assert command is not None
    counts = {transfer.transfer_id: 1 for transfer in command.page_transfers}
    coordinator.update_transfers(counts, counts)
    return request


def test_clear_contaminated_blocks_evicts_hisparse_host_blocks_from_host_pool():
    """HiSparse host block IDs index the host pool, not the GPU pool."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    host_pool = get_hisparse_coordinator(manager).host_manager.block_pool
    gpu_pool = manager.block_pool
    _add_hisparse_request(manager, "a", 4)
    _add_hisparse_request(manager, "b", 4)
    faulty = _add_hisparse_request(manager, "c", 4)
    host_ids, indexer_ids = manager.get_block_ids("c")[:2]
    # The host ID of c's last block is also the GPU ID of a block b caches.
    assert host_ids[-1] in manager.get_block_ids("b")[1]
    assert gpu_pool.blocks[host_ids[-1]].block_hash is not None

    _hisparse_sentinel(manager, faulty, 16)._clear_contaminated_blocks()

    assert gpu_pool.blocks[host_ids[-1]].block_hash is not None
    assert gpu_pool.blocks[indexer_ids[-1]].block_hash is None
    assert host_pool.blocks[host_ids[-1]].block_hash is None
    assert all(host_pool.blocks[i].block_hash is not None for i in host_ids[:-1])


def test_clear_contaminated_blocks_accepts_hisparse_host_ids_past_gpu_pool():
    """A host block ID past the GPU pool size must not be looked up there."""
    manager = make_hisparse_kv_cache_manager(16, 64, enable_caching=True)
    host_pool = get_hisparse_coordinator(manager).host_manager.block_pool
    # Freed host blocks stay cached, so the host pool hands out fresh IDs.
    for name in "abcd":
        manager.free(_add_hisparse_request(manager, name, 4))
    faulty = _add_hisparse_request(manager, "e", 4)
    host_ids = manager.get_block_ids("e")[0]
    assert host_ids[-1] >= manager.block_pool.num_gpu_blocks

    _hisparse_sentinel(manager, faulty, 16)._clear_contaminated_blocks()

    assert host_pool.blocks[host_ids[-1]].block_hash is None
