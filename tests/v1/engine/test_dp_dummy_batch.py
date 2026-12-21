# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc


def _make_dp_proc(batch_queue_size: int = 2) -> MagicMock:
    proc = MagicMock()
    proc.batch_queue_size = batch_queue_size
    proc.engines_running = True
    proc.has_coordinator = True
    proc.dp_group = object()
    proc.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cpu_distributed_timeout=None)
    )
    proc.model_executor.is_sleeping = False
    proc.scheduler.has_unfinished_requests.return_value = False
    proc.scheduler.make_stats.return_value = SimpleNamespace(iteration_records=None)
    proc._dp_synced_this_iter = False
    proc._dp_exec_flag = None
    proc._pending_dummy_futs = deque()
    proc._drain_pending_dummies = partial(DPEngineCoreProc._drain_pending_dummies, proc)
    proc._publish_dummy_iteration_records = partial(
        EngineCoreProc._publish_dummy_iteration_records, proc
    )
    proc._maybe_sync_dp_step = partial(DPEngineCoreProc._maybe_sync_dp_step, proc)
    return proc


def test_skip_dummy_when_no_dp_rank_executed(monkeypatch):
    proc = _make_dp_proc(batch_queue_size=2)
    reduced = []

    def fake_all_reduce(tensor, group, timeout=None):
        reduced.append(int(tensor[0].item()))
        return tensor

    monkeypatch.setattr("vllm.distributed.utils.cpu_all_reduce_", fake_all_reduce)

    proc._maybe_sync_dp_step(False)

    assert reduced == [0]
    assert proc._dp_synced_this_iter is True
    proc.model_executor.execute_dummy_batch.assert_not_called()
    proc.execute_dummy_batch.assert_not_called()


def test_async_dummy_when_peer_executed(monkeypatch):
    proc = _make_dp_proc(batch_queue_size=2)
    futs = [Future(), Future()]
    proc.model_executor.execute_dummy_batch.side_effect = futs

    def fake_all_reduce(tensor, group, timeout=None):
        tensor[0] = 1
        return tensor

    monkeypatch.setattr("vllm.distributed.utils.cpu_all_reduce_", fake_all_reduce)

    # First step enqueues an async dummy without blocking.
    proc._maybe_sync_dp_step(False)
    assert len(proc._pending_dummy_futs) == 1
    proc.model_executor.execute_dummy_batch.assert_called_once_with(non_block=True)

    # Second step hits batch_queue_size bound and resolves the oldest dummy.
    futs[0].set_result(["rec0"])
    proc._dp_synced_this_iter = False
    proc._maybe_sync_dp_step(False)
    assert len(proc._pending_dummy_futs) == 1
    assert proc.output_queue.put_nowait.call_count == 1

    # Draining at wave end resolves the remaining dummy future.
    futs[1].set_result(["rec1"])
    proc._drain_pending_dummies(block=True)
    assert len(proc._pending_dummy_futs) == 0
    assert proc.output_queue.put_nowait.call_count == 2


def test_idle_delayed_kv_free_skips_dp_sync(monkeypatch):
    proc = _make_dp_proc(batch_queue_size=2)
    proc.engines_running = False
    proc.scheduler.has_unfinished_requests.return_value = False

    def fail_all_reduce(*args, **kwargs):
        raise AssertionError("idle lone rank must not enter dp_group all_reduce")

    monkeypatch.setattr("vllm.distributed.utils.cpu_all_reduce_", fail_all_reduce)

    proc._maybe_sync_dp_step(False)

    assert proc._dp_synced_this_iter is False
    proc.model_executor.execute_dummy_batch.assert_not_called()


@pytest.mark.parametrize("has_inflight,expect_sleep", [(True, False), (False, True)])
def test_process_engine_step_sleep_depends_on_batch_queue(
    monkeypatch, has_inflight, expect_sleep
):
    proc = MagicMock()
    proc.step_fn.return_value = (None, False)
    proc.batch_queue = deque([object()]) if has_inflight else deque()
    proc.scheduler.has_requests.return_value = True

    slept = []
    monkeypatch.setattr("time.sleep", slept.append)
    monkeypatch.setattr("vllm.v1.engine.core.get_watch_dog", lambda: MagicMock())

    assert EngineCoreProc._process_engine_step(proc) is False
    assert bool(slept) is expect_sleep
